"""Stage 2 evaluation: top-1 accuracy, per-class F1 and the 43x43 confusion matrix.

Loads a checkpoint written by train_gtsrb_cnn.py, runs it over a prepared
split of data/gtsrb_cls/ and reports the three metrics required by the
project (context.md section 9):

  1. top-1 accuracy on the 12,630-image official test set (headline)
  2. per-class precision / recall / F1 + macro-F1 (sklearn)
  3. a 43x43 confusion matrix (row-normalised PNG) for failure analysis

Writes results.json + confusion_matrix.png to --out (default runs/cls/) and
prints the five worst classes by F1 (the interesting failures are expected
among the speed-limit variants).

Usage (from the repo root):
  python scripts/classifier/evaluate_cnn.py                       # best.pt on test
  python scripts/classifier/evaluate_cnn.py --split val           # sanity split
  python scripts/classifier/evaluate_cnn.py --weights runs/cls/pilot/best.pt --out runs/cls/pilot
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from torch.utils.data import DataLoader
from torchvision import datasets

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from sign_cnn import NUM_CLASSES, eval_transform, load_sign_cnn  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "gtsrb_cls"
RUNS = ROOT / "runs" / "cls"
DEFAULT_WEIGHTS = RUNS / "full" / "best.pt"
BATCH = 256


def load_class_names() -> dict[str, dict]:
    path = DATA / "class_names.json"
    if not path.exists():
        raise SystemExit(f"missing {path} -- run scripts/data_prep/prepare_gtsrb.py")
    return json.loads(path.read_text(encoding="utf-8"))


def predict(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logits = model(x)
            y_pred.append(logits.argmax(dim=1).cpu().numpy())
            y_true.append(y.numpy())
    return np.concatenate(y_true), np.concatenate(y_pred)


def plot_confusion(cm: np.ndarray, names: list[str], out: Path,
                   title: str) -> None:
    """Row-normalised 43x43 matrix: rows = true class, cols = predicted."""
    with np.errstate(invalid="ignore", divide="ignore"):
        norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xlabel("predicted class")
    ax.set_ylabel("true class")
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(names, rotation=90, fontsize=6)
    ax.set_yticklabels(names, fontsize=6)
    # annotate cells with >= 1% of a true class (the rest stay blank)
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            v = norm[i, j]
            if v >= 0.01:
                ax.text(j, i, f"{v:.2f}"[1:] if v < 1 else "1",
                        ha="center", va="center", fontsize=4.5,
                        color="white" if v > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02, label="row fraction")
    ax.set_title(f"{title}\n(rows normalised; cells >= 1% shown)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate the stage-2 CNN")
    ap.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    ap.add_argument("--split", choices=["train", "val", "test"], default="test")
    ap.add_argument("--out", type=Path, default=RUNS,
                    help="directory for results.json + confusion_matrix.png")
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--no-show", action="store_true",
                    help="only save the matrix PNG, don't open a window")
    args = ap.parse_args()
    if not args.weights.is_absolute():
        args.weights = ROOT / args.weights
    args.weights = args.weights.resolve()
    if not args.out.is_absolute():
        args.out = ROOT / args.out
    args.out = args.out.resolve()

    if not args.weights.exists():
        raise SystemExit(f"weights not found: {args.weights} "
                         "(train first: scripts/classifier/train_gtsrb_cnn.py)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    names_by_id = load_class_names()
    names = [names_by_id[str(i)]["name"] for i in range(NUM_CLASSES)]

    model = load_sign_cnn(str(args.weights), device)
    ds = datasets.ImageFolder(DATA / args.split, transform=eval_transform())
    if len(ds.classes) != NUM_CLASSES:
        raise SystemExit(f"{args.split}: {len(ds.classes)} classes != 43")
    loader = DataLoader(ds, batch_size=args.batch, num_workers=2,
                        pin_memory=device.type == "cuda")
    print(f"weights: {args.weights.relative_to(ROOT)}")
    print(f"split:   {args.split} ({len(ds):,} images), device {device.type}")

    y_true, y_pred = predict(model, loader, device)
    acc = float((y_true == y_pred).mean())
    p, r, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=range(NUM_CLASSES), zero_division=0)
    macro_f1 = float(f1_score(y_true, y_pred, labels=range(NUM_CLASSES),
                              average="macro", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=range(NUM_CLASSES))

    print(f"\ntop-1 accuracy : {acc:.4f}  ({int((y_true == y_pred).sum())}/"
          f"{len(y_true)})")
    print(f"macro-F1       : {macro_f1:.4f}")

    per_class = {}
    for i in range(NUM_CLASSES):
        per_class[str(i)] = {
            "name": names[i],
            "precision": round(float(p[i]), 4),
            "recall": round(float(r[i]), 4),
            "f1": round(float(f1[i]), 4),
            "support": int(support[i]),
        }
    worst = sorted(range(NUM_CLASSES), key=lambda i: f1[i])[:5]
    print("\nworst 5 classes by F1:")
    for i in worst:
        print(f"  {i:2d} {names[i]:<38} F1 {f1[i]:.3f}  "
              f"(P {p[i]:.3f} / R {r[i]:.3f}, n={support[i]})")

    args.out.mkdir(parents=True, exist_ok=True)
    results = {
        "stage": 2,
        "weights": str(args.weights.relative_to(ROOT)),
        "split": args.split,
        "n_images": len(ds),
        "top1_accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }
    res_path = args.out / "results.json"
    res_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    title = (f"Stage 2 CNN — 43-class confusion matrix ({args.split}, "
             f"acc {acc:.4f}, macro-F1 {macro_f1:.4f})")
    png_path = args.out / "confusion_matrix.png"
    plot_confusion(cm, names, png_path, title)
    print(f"\nresults -> {res_path.relative_to(ROOT)}")
    print(f"matrix  -> {png_path.relative_to(ROOT)}")

    if not args.no_show:
        print("close the window to finish")
        img = plt.imread(png_path)
        plt.figure(figsize=(14, 12))
        plt.imshow(img)
        plt.axis("off")
        plt.show()


if __name__ == "__main__":
    main()

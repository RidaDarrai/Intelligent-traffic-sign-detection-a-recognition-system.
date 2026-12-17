"""Graph Stage-2 training curves from runs/cls/<run>/history.csv.

Three panels in one figure, saved to runs/cls/plots/training_curves.png
(and opened in a window unless --no-show):

  losses      train vs val cross-entropy per epoch
  accuracy    train vs val accuracy per epoch + best-val marker
  lr          learning-rate schedule (3-epoch warmup -> cosine decay)

Usage (from the repo root):
  python scripts/classifier/plot_cls_metrics.py                  # full run
  python scripts/classifier/plot_cls_metrics.py --run pilot      # pilot run
  python scripts/classifier/plot_cls_metrics.py --no-show        # PNG only
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs" / "cls"
OUT = RUNS / "plots"


def load_history(csv_path: Path) -> dict[str, list[float]]:
    if not csv_path.exists():
        return {}
    cols: dict[str, list[float]] = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            for key, val in row.items():
                if key is None or val in (None, ""):
                    continue
                try:
                    cols.setdefault(key, []).append(float(val))
                except ValueError:
                    pass
    return cols


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot Stage-2 training curves")
    ap.add_argument("--run", default="full", choices=["full", "pilot"],
                    help="which run's history to plot")
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()

    history_path = RUNS / args.run / "history.csv"
    data = load_history(history_path)
    if not data:
        raise SystemExit(f"no history yet: {history_path.relative_to(ROOT)} "
                         "(train first: scripts/classifier/train_gtsrb_cnn.py)")

    x = [int(e) for e in data["epoch"]]
    best_i = max(range(len(data["val_acc"])), key=lambda i: data["val_acc"][i])

    OUT.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    ax = axes[0]
    ax.plot(x, data["train_loss"], label="train", linewidth=1.5)
    ax.plot(x, data["val_loss"], label="val", linewidth=1.5)
    ax.set_title("Cross-entropy loss (label smoothing 0.1)")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(x, data["train_acc"], label="train", linewidth=1.5)
    ax.plot(x, data["val_acc"], label="val", linewidth=1.5)
    bx, by = x[best_i], data["val_acc"][best_i]
    ax.plot(bx, by, "o", color="tab:red", zorder=5)
    ax.annotate(f"best {by:.4f} (ep {bx})", (bx, by), textcoords="offset points",
                xytext=(-6, -14), fontsize=8, color="tab:red", ha="right")
    ax.set_title("Accuracy")
    ax.set_xlabel("epoch")
    ax.set_ylabel("accuracy")
    ax.set_ylim(0.5, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[2]
    ax.plot(x, data["lr"], color="tab:orange")
    ax.set_title("Learning rate (warmup -> cosine)")
    ax.set_xlabel("epoch")
    ax.set_ylabel("lr")
    ax.grid(alpha=0.3)

    fig.suptitle(f"Stage 2 CNN — {args.run} run ({len(x)} epochs)")
    fig.tight_layout()
    png = OUT / "training_curves.png"
    fig.savefig(png, dpi=150)
    print(f"saved -> {png.relative_to(ROOT)}  ({len(x)} epochs, "
          f"best val acc {by:.4f} at epoch {bx})")

    if args.no_show:
        plt.close("all")
    else:
        print("close the window to finish")
        plt.show()


if __name__ == "__main__":
    main()

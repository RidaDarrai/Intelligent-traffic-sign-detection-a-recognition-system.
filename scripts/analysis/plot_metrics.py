"""Graph Stage-1 evaluation metrics over training time.

Reads the ultralytics results.csv written by every training run in
runs/detect/ (cv_fold{0-4}_{A,B} and final_{A,B}), stitches stage A and
stage B into one continuous epoch axis, and opens each chart in a window
plus saves it as PNG in runs/detect/plots/:

  metrics_cv.png      per-fold precision / recall / mAP50 / mAP50-95 vs epoch
  metrics_final.png   final model: metrics, losses and learning rate vs epoch
  cv_summary.png      per-fold best mAP50-95 with the CV mean

Usage (from the repo root):
  python scripts/analysis/plot_metrics.py                 # 3 chart windows + PNGs
  python scripts/analysis/plot_metrics.py --no-show       # PNGs only
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs" / "detect"
OUT = RUNS / "plots"
N_FOLDS = 5

M_P = "metrics/precision(B)"
M_R = "metrics/recall(B)"
M_50 = "metrics/mAP50(B)"
M_95 = "metrics/mAP50-95(B)"


# ---------------------------------------------------------------- data loading
def load_results(run_dir: Path) -> dict[str, list[float]]:
    """Read a run's results.csv into {column: [values per epoch]}."""
    csv_path = run_dir / "results.csv"
    if not csv_path.exists():
        return {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("epoch")]
    cols: dict[str, list[float]] = {}
    for row in rows:
        for key, val in row.items():
            if key is None or val in (None, ""):
                continue
            try:
                cols.setdefault(key, []).append(float(val))
            except ValueError:
                pass
    return cols


def stitch(a_dir: Path, b_dir: Path) -> dict[str, list[float]]:
    """Stage A epochs 1..n, then stage B continued after them (its own
    epoch counter restarts at 1, so offset it by stage A's length)."""
    a, b = load_results(a_dir), load_results(b_dir)
    if not b:
        return a
    if not a:
        return b
    offset = len(a.get("epoch", []))
    out = dict(a)
    for key, vals in b.items():
        out.setdefault(key, []).extend(vals)
    # epoch axis: stage A 1..n, then stage B n+1..n+m
    out["epoch"] = list(range(1, len(out["epoch"]) + 1))
    return out


def epochs(data: dict[str, list[float]]) -> list[int]:
    return [int(e) for e in data.get("epoch", [])]


# ---------------------------------------------------------------- figures
def plot_cv() -> None:
    """2x2 grid of the four detection metrics, one line per fold."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    panels = [
        (M_P, "Precision (B)"),
        (M_R, "Recall (B)"),
        (M_50, "mAP50 (B)"),
        (M_95, "mAP50-95 (B)"),
    ]
    plotted = False
    for ax, (col, title) in zip(axes.flat, panels):
        for k in range(N_FOLDS):
            data = stitch(RUNS / f"cv_fold{k}_A", RUNS / f"cv_fold{k}_B")
            if col not in data:
                continue
            ax.plot(epochs(data), data[col], label=f"fold {k}", linewidth=1.4)
            plotted = True
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.set_ylim(0, 1.02)
    if plotted:
        axes[0][0].legend(loc="lower right", fontsize=8)
    fig.suptitle("5-fold cross-validation — detection metrics per epoch (stage A + B)")
    fig.tight_layout()
    fig.savefig(OUT / "metrics_cv.png", dpi=150)


def plot_final() -> None:
    """Final model: metrics (2x2 top) + losses and lr (bottom row)."""
    data = stitch(RUNS / "final_A", RUNS / "final_B")
    if not data:
        print("  final run results.csv not found, skipping metrics_final.png")
        return
    x = epochs(data)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    for ax, (col, title) in zip(
        axes[0],
        [(M_P, "Precision (B)"), (M_R, "Recall (B)"), (M_50, "mAP50 (B)")],
    ):
        if col in data:
            ax.plot(x, data[col], color="tab:blue")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.set_ylim(0, 1.02)

    ax = axes[1][0]
    if M_95 in data:
        ax.plot(x, data[M_95], color="tab:blue", label="mAP50-95")
    ax.set_title("mAP50-95 (B)")
    ax.set_xlabel("epoch")
    ax.grid(alpha=0.3)
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8)

    ax = axes[1][1]
    for col, lbl, style in [
        ("train/box_loss", "train box", "-"),
        ("train/cls_loss", "train cls", "-"),
        ("train/dfl_loss", "train dfl", "-"),
        ("val/box_loss", "val box", "--"),
        ("val/cls_loss", "val cls", "--"),
        ("val/dfl_loss", "val dfl", "--"),
    ]:
        if col in data:
            ax.plot(x, data[col], style, label=lbl, linewidth=1.2)
    ax.set_title("Losses (solid=train, dashed=val)")
    ax.set_xlabel("epoch")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)

    ax = axes[1][2]
    if "lr/pg0" in data:
        ax.plot(x, data["lr/pg0"], color="tab:orange")
    ax.set_title("Learning rate (pg0)")
    ax.set_xlabel("epoch")
    ax.grid(alpha=0.3)

    fig.suptitle("Final model (trained on all 600 images) — metrics over time")
    fig.tight_layout()
    fig.savefig(OUT / "metrics_final.png", dpi=150)


def plot_cv_summary() -> None:
    """Bar chart of each fold's best mAP50-95 from cv_results.json."""
    path = RUNS / "cv_results.json"
    if not path.exists():
        print("  cv_results.json not found, skipping cv_summary.png")
        return
    cv = json.loads(path.read_text(encoding="utf-8"))
    folds = cv.get("folds", [])
    if not folds:
        print("  no folds recorded in cv_results.json, skipping cv_summary.png")
        return
    labels = [f["tag"].replace("cv_fold", "fold ") for f in folds]
    best = [f["stage_b"]["mAP50_95"] for f in folds]
    mean = sum(best) / len(best)

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, best, color="tab:blue", alpha=0.8)
    ax.axhline(mean, color="tab:red", linestyle="--", label=f"mean = {mean:.4f}")
    for bar, v in zip(bars, best):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.004, f"{v:.4f}",
                ha="center", fontsize=9)
    ax.set_ylim(min(best) - 0.03, max(best) + 0.015)
    ax.set_ylabel("best mAP50-95 (stage B)")
    ax.set_title("5-fold CV summary — best epoch per fold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "cv_summary.png", dpi=150)


def main() -> None:
    p = argparse.ArgumentParser(description="Graph Stage-1 training metrics over time")
    p.add_argument("--no-show", action="store_true",
                   help="only save PNGs, don't open windows")
    args = p.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    print(f"saving charts to {OUT}")
    plot_cv()
    plot_final()
    plot_cv_summary()
    for name in ("metrics_cv.png", "metrics_final.png", "cv_summary.png"):
        f = OUT / name
        print(f"  {'OK ' if f.exists() else 'MISS'} {name}")
    if args.no_show:
        plt.close("all")
    else:
        print("close each window to finish")
        plt.show()


if __name__ == "__main__":
    main()

"""Sanity-test the stage-2 CNN on random crops from the GTSRB dataset.

The classifier counterpart of scripts/analysis/test_random.py: picks N random
images from a split, runs the trained SignCNN on them, pops up a grid window
with the predicted class + confidence under each crop (green = correct,
red = wrong, ground truth in the title), prints an accuracy readout for the
sample, and saves the annotated grid + a summary JSON to
runs/cls/random_test/.

Usage (from the repo root):
  python scripts/classifier/test_random_cls.py                     # 12 from test
  python scripts/classifier/test_random_cls.py --n 20 --split val
  python scripts/classifier/test_random_cls.py --seed 7 --weights runs/cls/pilot/best.pt
  python scripts/classifier/test_random_cls.py --no-show           # save only
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from sign_cnn import eval_transform, load_sign_cnn  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "gtsrb_cls"
RUNS = ROOT / "runs" / "cls"
DEFAULT_WEIGHTS = RUNS / "full" / "best.pt"
OUT_DIR = RUNS / "random_test"


def main() -> None:
    ap = argparse.ArgumentParser(description="Test the CNN on random dataset crops")
    ap.add_argument("--n", type=int, default=12, help="number of images")
    ap.add_argument("--split", choices=["train", "val", "test"], default="test")
    ap.add_argument("--seed", type=int, default=None, help="random seed")
    ap.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()
    if not args.weights.is_absolute():
        args.weights = ROOT / args.weights
    args.weights = args.weights.resolve()

    if not args.weights.exists():
        raise SystemExit(f"weights not found: {args.weights} "
                         "(train first: scripts/classifier/train_gtsrb_cnn.py)")
    names_by_id = json.loads((DATA / "class_names.json").read_text(encoding="utf-8"))

    pool = sorted((DATA / args.split).glob("*/*.png"))
    if not pool:
        raise SystemExit(f"no images in {DATA / args.split}")
    rng = random.Random(args.seed)
    picks = rng.sample(pool, min(args.n, len(pool)))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_sign_cnn(str(args.weights), device)
    tf = eval_transform()

    rows = []
    tensors = []
    for path in picks:
        true_id = int(path.parent.name)
        img = Image.open(path).convert("RGB")
        tensors.append(tf(img))
        with torch.no_grad():
            logits = model(torch.stack(tensors[-1:]).to(device))
        probs = torch.softmax(logits, dim=1)[0]
        conf_t, pred_t = probs.max(dim=0)
        conf = conf_t.item()
        pred_id = int(pred_t)
        rows.append({
            "image": str(path.relative_to(DATA)),
            "true_id": true_id,
            "true_name": names_by_id[str(true_id)]["name"],
            "pred_id": pred_id,
            "pred_name": names_by_id[str(pred_id)]["name"],
            "confidence": round(conf, 4),
            "correct": pred_id == true_id,
            "_tensor": tensors[-1],
        })

    n_correct = sum(r["correct"] for r in rows)
    print(f"model:   {args.weights.relative_to(ROOT)}  ({device.type})")
    print(f"sample:  {len(rows)} images from {args.split}\n")
    for r in rows:
        flag = "OK  " if r["correct"] else "MISS"
        print(f"{flag} {r['image']:<26} {r['true_name']:<38} -> "
              f"{r['pred_name']:<38} {r['confidence']:.3f}")
    print(f"\naccuracy on this sample: {n_correct}/{len(rows)} = "
          f"{n_correct / len(rows):.3f}")

    # ---------------------------------------------------------- grid window
    cols = 4
    n_rows = (len(rows) + cols - 1) // cols
    fig, axes = plt.subplots(n_rows, cols, figsize=(3.2 * cols, 3.6 * n_rows))
    axes = axes.ravel() if hasattr(axes, "ravel") else [axes]
    for ax in axes:
        ax.axis("off")
    for ax, r in zip(axes, rows):
        ax.imshow(r["_tensor"].permute(1, 2, 0).numpy() * 0.5 + 0.5)
        color = "tab:green" if r["correct"] else "tab:red"
        verdict = "correct" if r["correct"] else "WRONG"
        ax.set_title(f"pred {r['pred_id']} {r['pred_name']}\n"
                     f"conf {r['confidence']:.3f} — {verdict}",
                     fontsize=8, color=color)
        ax.set_xlabel(f"GT {r['true_id']} {r['true_name']}", fontsize=7)
    fig.suptitle(f"Stage 2 CNN — {len(rows)} random {args.split} crops "
                 f"({n_correct}/{len(rows)} correct)", fontsize=12)
    fig.tight_layout()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    grid_png = OUT_DIR / "random_test_grid.png"
    fig.savefig(grid_png, dpi=150)
    summary = {
        "weights": str(args.weights.relative_to(ROOT)),
        "split": args.split,
        "seed": args.seed,
        "n": len(rows),
        "n_correct": n_correct,
        "sample_accuracy": round(n_correct / len(rows), 4),
        "predictions": [{k: v for k, v in r.items() if k != "_tensor"}
                        for r in rows],
    }
    summary_path = OUT_DIR / "random_test_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\ngrid    -> {grid_png.relative_to(ROOT)}")
    print(f"summary -> {summary_path.relative_to(ROOT)}")

    if args.no_show:
        plt.close(fig)
    else:
        print("close the window to finish")
        plt.show()


if __name__ == "__main__":
    main()

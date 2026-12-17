"""Stage 2 training: hand-built 43-class sign CNN on the GTSRB crops.

Data (prepared by scripts/data_prep/prepare_gtsrb.py, validated in context.md
section 5): 33,359 train / 5,850 val / 12,630 test images at 48x48, split by
track so there is zero leakage between train and val. All 43 classes are in
every split, so no cross-validation is needed here.

Recipe (context.md section 9):
  * CrossEntropy with label smoothing 0.1 (logits output, no softmax)
  * AdamW lr 1e-3, weight decay 1e-4
  * 3-epoch linear warmup -> cosine decay to ~0
  * <=60 epochs, batch 128, early stop patience 10 on val accuracy
  * augmentation: +-10 deg rotation, brightness/contrast jitter, small
    zoom/translate -- NO horizontal flip (mirroring changes sign meaning)
  * seed 0, workers 2, per-epoch checkpoint, resumable via train_state.json

RESUMABLE: like Stage 1 -- runs/cls/train_state.json tracks epochs completed
and last.pt holds model+optimizer+scaler state for every epoch. If the run
dies (crash, Ctrl+C, sleep), rerun the same command: it picks up where it
stopped. Use --fresh to discard progress.

Usage (from the repo root):
  python scripts/classifier/train_gtsrb_cnn.py --pilot     # 2-epoch smoke test -> runs/cls/pilot/
  python scripts/classifier/train_gtsrb_cnn.py             # full training -> runs/cls/
  python scripts/classifier/train_gtsrb_cnn.py --fresh     # ignore saved state, start over
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from sign_cnn import IMG_SIZE, NUM_CLASSES, SignCNN, count_parameters  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "gtsrb_cls"
RUNS = ROOT / "runs" / "cls"

# recipe defaults (context.md section 9)
EPOCHS = 60
BATCH = 128
LR = 1e-3
WD = 1e-4
WARMUP_EPOCHS = 3
PATIENCE = 10
SEED = 0
WORKERS = 2
LABEL_SMOOTHING = 0.1

# normalisation: [-1, 1] range, enough for a from-scratch 48px classifier
NORM = transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])


# ------------------------------------------------------------------ data
def build_transforms(train: bool) -> transforms.Compose:
    if not train:
        return transforms.Compose([transforms.ToTensor(), NORM])
    return transforms.Compose([
        # +-10 deg, small zoom + shift; NO RandomHorizontalFlip on purpose
        transforms.RandomAffine(
            degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)
        ),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        NORM,
    ])


def build_loader(split: str, train: bool, batch: int, workers: int,
                 seed: int) -> DataLoader:
    ds = datasets.ImageFolder(DATA / split, transform=build_transforms(train))
    if len(ds.classes) != NUM_CLASSES:
        raise SystemExit(f"{split}: found {len(ds.classes)} classes, "
                         f"expected {NUM_CLASSES}")
    # ImageFolder sorts class dir names ('00'..'42') -> index == class id
    gen = torch.Generator().manual_seed(seed)
    return DataLoader(
        ds,
        batch_size=batch,
        shuffle=train,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
        drop_last=False,
        generator=gen if train else None,
    )


# ------------------------------------------------------------------ schedule
def make_scheduler(optimizer, max_epochs: int):
    """3-epoch linear warmup, then cosine decay to ~0."""

    def lr_lambda(epoch: int) -> float:
        if epoch < WARMUP_EPOCHS:
            return (epoch + 1) / WARMUP_EPOCHS
        t = (epoch - WARMUP_EPOCHS) / max(1, max_epochs - 1 - WARMUP_EPOCHS)
        return 0.5 * (1.0 + math.cos(math.pi * min(t, 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ------------------------------------------------------------------ state
def load_state(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def save_state(path: Path, state: dict) -> None:
    path.write_text(json.dumps(state, indent=2), encoding="utf-8")


# ------------------------------------------------------------------ one epoch
def run_epoch(model, loader, criterion, device, *, optimizer=None,
              scaler=None, amp: bool = True):
    train = optimizer is not None
    model.train(train)
    loss_sum, correct, seen = 0.0, 0, 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        if train:
            optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", enabled=train and amp):
            logits = model(x)
            loss = criterion(logits, y)
        if train:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        loss_sum += loss.item() * y.size(0)
        correct += (logits.argmax(dim=1) == y).sum().item()
        seen += y.size(0)
    return loss_sum / seen, correct / seen


# ------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pilot", action="store_true",
                    help="2-epoch smoke test, output to runs/cls/pilot/")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--wd", type=float, default=WD)
    ap.add_argument("--patience", type=int, default=PATIENCE)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--workers", type=int, default=WORKERS)
    ap.add_argument("--no-amp", action="store_true", help="disable mixed precision")
    ap.add_argument("--fresh", action="store_true", help="discard saved state")
    args = ap.parse_args()

    if args.pilot:
        args.epochs = min(args.epochs, 2)
        args.patience = max(args.patience, args.epochs)   # never stop early
    run_name = "pilot" if args.pilot else "full"
    out_dir = RUNS / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "train_state.json"
    best_path = out_dir / "best.pt"
    last_path = out_dir / "last.pt"
    history_path = out_dir / "history.csv"
    amp = not args.no_amp and torch.cuda.is_available()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print("WARNING: CUDA not available, training on CPU")

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    train_loader = build_loader("train", True, args.batch, args.workers, args.seed)
    val_loader = build_loader("val", False, args.batch, args.workers, args.seed)
    print(f"device:  {device.type}"
          + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    print(f"data:    {len(train_loader.dataset):,} train / "
          f"{len(val_loader.dataset):,} val, {NUM_CLASSES} classes")
    print(f"run:     {run_name} -> {out_dir.relative_to(ROOT)}")

    model = SignCNN().to(device)
    print(f"model:   SignCNN, {count_parameters(model):,} trainable params")
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.wd)
    scheduler = make_scheduler(optimizer, args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    # resume
    start_epoch, best_acc, best_epoch, since_improve = 0, -1.0, -1, 0
    state = {} if args.fresh else load_state(state_path)
    if not args.fresh and last_path.exists() and state.get("epochs_done", 0) > 0:
        ckpt = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        for _ in range(ckpt["epoch"] + 1):
            scheduler.step()          # keep the lr schedule in sync
        start_epoch = ckpt["epoch"] + 1
        best_acc = state.get("best_val_acc", -1.0)
        best_epoch = state.get("best_epoch", -1)
        since_improve = state.get("epochs_since_improve", 0)
        print(f"resume:  epoch {start_epoch}/{args.epochs}, "
              f"best val acc {best_acc:.4f} (epoch {best_epoch})")

    config = {k: v for k, v in vars(args).items()}
    config.update({"device": device.type, "amp": amp,
                   "warmup_epochs": WARMUP_EPOCHS,
                   "label_smoothing": LABEL_SMOOTHING,
                   "params": count_parameters(model)})
    (out_dir / "config.json").write_text(json.dumps(config, indent=2),
                                         encoding="utf-8")
    new_history = not history_path.exists()
    hist = history_path.open("a", newline="", encoding="utf-8")
    hist_writer = csv.writer(hist)
    if new_history:
        hist_writer.writerow(["epoch", "train_loss", "train_acc",
                              "val_loss", "val_acc", "lr", "seconds"])

    print(f"\n{'ep':>3} {'train_loss':>10} {'train_acc':>9} {'val_loss':>10} "
          f"{'val_acc':>8} {'lr':>9} {'sec':>6}")
    stopped_early = False
    try:
        for epoch in range(start_epoch, args.epochs):
            t0 = time.time()
            tr_loss, tr_acc = run_epoch(
                model, train_loader, criterion, device,
                optimizer=optimizer, scaler=scaler, amp=amp)
            va_loss, va_acc = run_epoch(model, val_loader, criterion, device,
                                        amp=False)
            scheduler.step()
            lr = optimizer.param_groups[0]["lr"]
            secs = time.time() - t0

            hist_writer.writerow([epoch, f"{tr_loss:.4f}", f"{tr_acc:.4f}",
                                  f"{va_loss:.4f}", f"{va_acc:.4f}",
                                  f"{lr:.6f}", f"{secs:.1f}"])
            hist.flush()

            improved = va_acc > best_acc + 1e-4
            if improved:
                best_acc, best_epoch, since_improve = va_acc, epoch, 0
                torch.save({"model": model.state_dict(), "epoch": epoch,
                            "val_acc": va_acc},
                           best_path)
            else:
                since_improve += 1

            state.update({
                "run": run_name, "status": "running",
                "epochs_done": epoch + 1, "total_epochs": args.epochs,
                "best_val_acc": best_acc, "best_epoch": best_epoch,
                "epochs_since_improve": since_improve,
            })
            save_state(state_path, state)
            torch.save({"model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scaler": scaler.state_dict(), "epoch": epoch},
                       last_path)

            print(f"{epoch:>3} {tr_loss:>10.4f} {tr_acc:>9.4f} {va_loss:>10.4f} "
                  f"{va_acc:>8.4f} {lr:>9.5f} {secs:>6.1f}"
                  + ("  *best*" if improved else ""), flush=True)

            if since_improve >= args.patience:
                print(f"early stop: no val improvement for {args.patience} "
                      f"epochs (best epoch {best_epoch}, acc {best_acc:.4f})")
                stopped_early = True
                break
    except KeyboardInterrupt:
        print("\ninterrupted -- rerun the same command to resume")
    finally:
        hist.close()

    state.update({"status": "done" if not stopped_early else "early_stopped",
                  "best_val_acc": best_acc, "best_epoch": best_epoch,
                  "epochs_done": min(state.get("epochs_done", 0), args.epochs)})
    save_state(state_path, state)
    print(f"\nbest: epoch {best_epoch} val acc {best_acc:.4f} -> "
          f"{best_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

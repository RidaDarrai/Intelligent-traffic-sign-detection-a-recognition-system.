"""Stage-level inference profiler: warm-up vs detector vs classifier.

Times each stage of the two-stage pipeline separately so speed work can be
aimed at the stage that actually dominates. Run before and after any
optimization to compare.

Usage (from the repo root):
  python scripts/analysis/profile_inference.py --frames 20 --conf 0.25
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "inference"))
sys.path.insert(0, str(ROOT / "scripts" / "common"))

from predict import DEFAULT_CLS, DEFAULT_DET, IMGSZ, classify_crops, process_frame, resolve_weights  # noqa: E402
from sign_cnn import load_sign_cnn  # noqa: E402

SCENES_DIR = ROOT / "data" / "gtsdb" / "FullIJCNN2013"


def load_scenes(limit: int) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    for path in sorted(SCENES_DIR.glob("*.ppm")):
        img = cv2.imread(str(path))
        if img is None or img.shape[:2] != (800, 1360):
            continue
        frames.append(img)
        if len(frames) >= limit:
            break
    if not frames:
        raise SystemExit(f"no 1360x800 scenes found under {SCENES_DIR}")
    return frames


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def stats(times_ms: list[float]) -> str:
    return (
        f"mean {statistics.mean(times_ms):7.1f}   "
        f"min {min(times_ms):7.1f}   max {max(times_ms):7.1f}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Profile detector vs classifier time")
    ap.add_argument("--frames", type=int, default=20, help="scenes to measure over")
    ap.add_argument("--conf", type=float, default=0.25, help="detector threshold")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frames = load_scenes(args.frames)

    name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"device: {device.type.upper()} ({name})")
    print(f"frames: {len(frames)}   imgsz: {IMGSZ}   conf: {args.conf}")

    detector = YOLO(str(resolve_weights(DEFAULT_DET)))
    classifier = load_sign_cnn(str(DEFAULT_CLS), device)

    # 1) warm-up: first call pays one-off CUDA kernel / cudnn setup costs
    sync(device)
    t0 = time.perf_counter()
    process_frame(detector, classifier, frames[0], device, args.conf)
    sync(device)
    warmup_ms = (time.perf_counter() - t0) * 1000

    # 2) detector only
    det_times: list[float] = []
    det_results = []
    for img in frames:
        sync(device)
        t0 = time.perf_counter()
        res = detector(img, conf=args.conf, imgsz=IMGSZ, verbose=False)[0]
        sync(device)
        det_times.append((time.perf_counter() - t0) * 1000)
        det_results.append(res)

    # 3) classifier only (crops pre-extracted from the detections above)
    cls_times: list[float] = []
    n_crops = 0
    for img, res in zip(frames, det_results):
        if res.boxes is None or len(res.boxes) == 0:
            continue
        height, width = img.shape[:2]
        crops = []
        for x1, y1, x2, y2 in res.boxes.xyxy.cpu().numpy().astype(int):
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(width, x2), min(height, y2)
            if x2 - x1 >= 2 and y2 - y1 >= 2:
                crops.append(img[y1:y2, x1:x2])
        if not crops:
            continue
        sync(device)
        t0 = time.perf_counter()
        classify_crops(classifier, crops, device)
        sync(device)
        cls_times.append((time.perf_counter() - t0) * 1000)
        n_crops += len(crops)

    # 4) end-to-end
    e2e_times: list[float] = []
    for img in frames:
        sync(device)
        t0 = time.perf_counter()
        process_frame(detector, classifier, img, device, args.conf)
        sync(device)
        e2e_times.append((time.perf_counter() - t0) * 1000)

    print()
    print(f"warm-up (first call, one-off)   {warmup_ms:8.1f} ms")
    print(f"detector  imgsz={IMGSZ:<5}      {stats(det_times)} ms")
    if cls_times:
        print(
            f"classifier (frames with signs)  {stats(cls_times)} ms   "
            f"({n_crops} crops, {statistics.mean(cls_times):.1f} ms/frame)"
        )
    else:
        print("classifier                      no crops found")
    print(f"end-to-end process_frame        {stats(e2e_times)} ms")
    mean_e2e = statistics.mean(e2e_times)
    print(f"=> after warm-up: {mean_e2e:.1f} ms/frame  ({1000 / mean_e2e:.1f} fps)")


if __name__ == "__main__":
    main()

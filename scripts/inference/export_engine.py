"""Compile the trained detector into a TensorRT engine for fast GPU inference.

The engine runs the detector ~1.4x faster than the PyTorch weights on an
RTX 3060 (20 -> 14 ms at imgsz 1280) with identical outputs within 1 px.
Loaders pick it up automatically via predict.resolve_weights() whenever
best.engine sits next to best.pt.

Usage (from the repo root):
  python scripts/inference/export_engine.py

Requires: tensorrt (pip install tensorrt-cu13), nvidia-modelopt, onnx.
Re-run whenever the detector is retrained (the engine is a compiled copy
of a specific .pt and will not pick up new weights on its own).
"""

from __future__ import annotations

import sys
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "inference"))

from predict import DEFAULT_DET, IMGSZ  # noqa: E402


def main() -> None:
    if not DEFAULT_DET.exists():
        raise SystemExit(f"missing detector weights: {DEFAULT_DET}")
    print(f"source: {DEFAULT_DET.relative_to(ROOT)}   imgsz: {IMGSZ}")
    model = YOLO(str(DEFAULT_DET))
    path = model.export(format="engine", imgsz=IMGSZ, half=True)
    print(f"engine ready: {path}")


if __name__ == "__main__":
    main()

"""End-to-end inference: Stage-1 detector boxes -> Stage-2 CNN labels + confidence.

The integration of both trained models (context.md checklist section 8):

    input (image / video file / webcam)
      -> YOLOv8s "sign" detector (runs/detect/final_B/weights/best.pt)
      -> ROI-tight crop per box, resized to 48x48 (same as training)
      -> SignCNN (runs/cls/full/best.pt) -> 43-class softmax
      -> overlay: box + class name + confidences

Confidence convention: the CNN confidence is reported per sign; the combined
score shown when sorting is det_conf * cls_conf (both stages must agree).

Usage (from the repo root):
  python scripts/inference/predict.py --source path/to/photo.jpg
  python scripts/inference/predict.py --source video.mp4 --show
  python scripts/inference/predict.py --source 0                # webcam, q to quit
  flags: --det-weights --cls-weights --conf (detector threshold)
         --save PATH (default: runs/inference/<name>_pred.<ext>)
         --no-show --no-save
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from sign_cnn import IMG_SIZE, eval_transform, load_sign_cnn  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "runs" / "inference"
DEFAULT_DET = ROOT / "runs" / "detect" / "final_B" / "weights" / "best.pt"
DEFAULT_CLS = ROOT / "runs" / "cls" / "full" / "best.pt"
CLASS_NAMES_JSON = ROOT / "data" / "gtsrb_cls" / "class_names.json"
IMGSZ = 1280
BOX_COLOR = (60, 255, 60)       # BGR, brighter green so boxes read on any scene
BOX_THICKNESS = 4
TEXT_BG = (20, 20, 20)


def load_class_names() -> list[str]:
    data = json.loads(CLASS_NAMES_JSON.read_text(encoding="utf-8"))
    return [data[str(i)]["name"] for i in range(43)]


def resolve_weights(path: Path) -> Path:
    """Prefer a compiled TensorRT engine next to the .pt when one exists.

    The engine (exported by scripts/inference/export_engine.py) runs the
    detector ~1.4x faster on the GPU; outputs match the .pt within 1 px.
    Falls back to the PyTorch weights when no engine is present.
    """
    engine = path.with_suffix(".engine")
    return engine if engine.exists() else path


def classify_crops(cls_model, crops_bgr: list[np.ndarray], device) -> list[tuple[int, float]]:
    """Crop a list of BGR ROIs -> (class id, confidence) per crop."""
    if not crops_bgr:
        return []
    tf = eval_transform()
    batch = []
    for crop in crops_bgr:
        h, w = crop.shape[:2]
        interp = cv2.INTER_AREA if h > IMG_SIZE else cv2.INTER_CUBIC
        resized = cv2.resize(crop, (IMG_SIZE, IMG_SIZE), interpolation=interp)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        batch.append(tf(rgb))
    with torch.no_grad():
        logits = cls_model(torch.stack(batch).to(device))
        probs = torch.softmax(logits, dim=1).cpu()
    conf, idx = probs.max(dim=1)
    return [(int(i), float(c)) for i, c in zip(idx, conf)]


def annotate(frame: np.ndarray, detections: list[dict], names: list[str]) -> np.ndarray:
    out = frame.copy()
    for d in detections:
        x1, y1, x2, y2 = d["box"]
        cv2.rectangle(out, (x1, y1), (x2, y2), BOX_COLOR, BOX_THICKNESS)
        label = f"{names[d['class_id']]} {d['cls_conf']:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(y1 - 4, th + 6)
        cv2.rectangle(out, (x1, ty - th - 6), (x1 + tw + 4, ty + 4), TEXT_BG, -1)
        cv2.putText(out, label, (x1 + 2, ty - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def process_frame(detector, cls_model, frame: np.ndarray, device,
                  conf_thresh: float) -> list[dict]:
    """One frame -> list of detections sorted by combined score (desc)."""
    res = detector(frame, conf=conf_thresh, imgsz=IMGSZ, verbose=False)[0]
    dets: list[dict] = []
    if res.boxes is None or len(res.boxes) == 0:
        return dets
    xyxy = res.boxes.xyxy.cpu().numpy().astype(int)
    det_conf = res.boxes.conf.cpu().numpy()
    h, w = frame.shape[:2]
    kept: list[tuple[tuple[int, int, int, int], float]] = []
    crops: list[np.ndarray] = []
    for (x1, y1, x2, y2), dc in zip(xyxy, det_conf):
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        kept.append(((x1, y1, x2, y2), float(dc)))
        crops.append(frame[y1:y2, x1:x2])            # ROI-tight, as trained
    if not crops:
        return dets
    classes = classify_crops(cls_model, crops, device)   # one batched call
    for (box, dc), (cls_id, cls_conf) in zip(kept, classes):
        dets.append({"box": box,
                     "det_conf": dc,
                     "class_id": cls_id,
                     "cls_conf": cls_conf,
                     "score": dc * cls_conf})
    dets.sort(key=lambda d: d["score"], reverse=True)
    return dets


def resolve_source(src: str):
    """-> ('image'|'video'|'cam', path or index)"""
    if src.isdigit():
        return "cam", int(src)
    path = Path(src)
    if not path.is_absolute():
        path = Path.cwd() / path
    if not path.exists():
        raise SystemExit(f"source not found: {path}")
    ext = path.suffix.lower()
    if ext in (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".ppm", ".tif", ".tiff"):
        return "image", path
    if ext in (".mp4", ".avi", ".mov", ".mkv", ".webm", ".mpg", ".mpeg"):
        return "video", path
    raise SystemExit(f"unsupported source type: {ext}")


def run_image(detector, cls_model, path: Path, names, device, args) -> None:
    frame = cv2.imread(str(path))
    if frame is None:
        raise SystemExit(f"unreadable image: {path}")
    t0 = time.time()
    dets = process_frame(detector, cls_model, frame, device, args.conf)
    annotated = annotate(frame, dets, names)
    ms = (time.time() - t0) * 1000

    print(f"{path.name}: {len(dets)} sign(s) in {ms:.0f} ms")
    for d in dets:
        print(f"  {names[d['class_id']]:<40} cls {d['cls_conf']:.3f}  "
              f"det {d['det_conf']:.3f}  score {d['score']:.3f}")
    if not args.no_save:
        out = Path(args.save) if args.save else \
            OUT_DIR / f"{path.stem}_pred{path.suffix}"
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), annotated)
        print(f"saved -> {out}")
    if not args.no_show:
        cv2.imshow("sign detection + recognition", annotated)
        print("press any key in the image window to close")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def run_video(detector, cls_model, source, names, device, args,
              is_cam: bool) -> None:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {'webcam' if is_cam else source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    fps = fps if 1 <= fps <= 240 else 25.0
    writer = None
    if not args.no_save and not is_cam:
        out_path = Path(args.save) if args.save else \
            OUT_DIR / f"{Path(source).stem}_pred.mp4"
        out_path.parent.mkdir(parents=True, exist_ok=True)
    frame_i, total = 0, 0
    t_start = time.time()
    print(f"processing {'webcam' if is_cam else source} "
          f"({'live window, q to quit' if args.show else 'no preview'}) ...")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            dets = process_frame(detector, cls_model, frame, device, args.conf)
            annotated = annotate(frame, dets, names)
            frame_i += 1
            total += len(dets)
            if frame_i % 30 == 0 or (is_cam and frame_i < 5):
                print(f"  frame {frame_i}: {len(dets)} sign(s), "
                      f"{frame_i / (time.time() - t_start):.1f} fps")
            if not args.no_save and not is_cam:
                if writer is None:
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(
                        str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                        fps, (w, h))
                writer.write(annotated)
            if args.show:
                cv2.imshow("sign detection + recognition", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):            # q or ESC
                    break
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
            print(f"saved -> {out_path}")
        cv2.destroyAllWindows()
    elapsed = time.time() - t_start
    print(f"{frame_i} frames, {total} detections, {elapsed:.1f}s "
          f"({frame_i / max(elapsed, 1e-9):.1f} fps)")


def main() -> None:
    ap = argparse.ArgumentParser(description="End-to-end sign detection + recognition")
    ap.add_argument("--source", required=True,
                    help="image path, video path, or webcam index (e.g. 0)")
    ap.add_argument("--det-weights", type=Path, default=DEFAULT_DET)
    ap.add_argument("--cls-weights", type=Path, default=DEFAULT_CLS)
    ap.add_argument("--conf", type=float, default=0.25,
                    help="detector confidence threshold")
    ap.add_argument("--save", type=Path, default=None,
                    help="output path (default: runs/inference/<name>_pred.*)")
    ap.add_argument("--show", action="store_true",
                    help="live preview window (default for images)")
    ap.add_argument("--no-show", action="store_true", help="never open a window")
    ap.add_argument("--no-save", action="store_true", help="don't write output")
    args = ap.parse_args()

    for attr in ("det_weights", "cls_weights"):
        p = getattr(args, attr)
        if not p.is_absolute():
            p = ROOT / p
        setattr(args, attr, p.resolve())
    for p, what in ((args.det_weights, "detector"), (args.cls_weights, "classifier")):
        if not p.exists():
            raise SystemExit(f"{what} weights not found: {p}")

    # images show by default; videos/cam only with --show
    kind, source = resolve_source(args.source)
    if kind == "image":
        args.show = not args.no_show
    elif kind == "cam":
        if args.no_show:
            raise SystemExit("webcam without --show would do nothing; drop --no-show")
        args.show = True
    else:
        args.show = args.show and not args.no_show

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    names = load_class_names()
    det_path = resolve_weights(Path(args.det_weights))
    detector = YOLO(str(det_path))
    cls_model = load_sign_cnn(str(args.cls_weights), device)
    print(f"detector: {det_path.relative_to(ROOT)}")
    print(f"classifier: {args.cls_weights.relative_to(ROOT)} ({device.type})")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if kind == "image":
        run_image(detector, cls_model, source, names, device, args)
    else:
        run_video(detector, cls_model, source, names, device, args,
                  is_cam=(kind == "cam"))


if __name__ == "__main__":
    main()

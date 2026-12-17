from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts" / "common"))
sys.path.insert(0, str(ROOT / "scripts" / "inference"))

from predict import process_frame  # noqa: E402
from sign_cnn import load_sign_cnn  # noqa: E402

DET_WEIGHTS = ROOT / "runs" / "detect" / "final_B" / "weights" / "best.pt"
CLS_WEIGHTS = ROOT / "runs" / "cls" / "full" / "best.pt"
CLASS_NAMES_FILE = ROOT / "data" / "gtsrb_cls" / "class_names.json"
DET_RESULTS_FILE = ROOT / "runs" / "detect" / "final_results.json"
CLS_RESULTS_FILE = ROOT / "runs" / "cls" / "results.json"
COMBINED_RESULTS_FILE = ROOT / "runs" / "combined" / "results.json"


st.set_page_config(
    page_title="Traffic Sign Intelligence",
    page_icon="🚦",
    layout="wide",
)


@st.cache_resource
def load_models() -> tuple[YOLO, torch.nn.Module, torch.device, list[str]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detector = YOLO(str(DET_WEIGHTS))
    classifier = load_sign_cnn(str(CLS_WEIGHTS), device)
    names_data = json.loads(CLASS_NAMES_FILE.read_text(encoding="utf-8"))
    names = [names_data[str(i)]["name"] for i in range(43)]
    return detector, classifier, device, names


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def show_metric_cards() -> None:
    det = load_json(DET_RESULTS_FILE)
    cls = load_json(CLS_RESULTS_FILE)
    combined = load_json(COMBINED_RESULTS_FILE)

    cols = st.columns(4)
    cols[0].metric("Detector precision", f"{det['test']['precision']:.2%}")
    cols[1].metric("Detector recall", f"{det['test']['recall']:.2%}")
    cols[2].metric("Classifier top-1", f"{cls['top1_accuracy']:.2%}")
    cols[3].metric("Classifier macro-F1", f"{cls['macro_f1']:.2%}")

    st.caption(
        f"Combined GTSDB test: {combined['combined']['precision']:.2%} precision, "
        f"{combined['combined']['recall']:.2%} recall, "
        f"{combined['class_accuracy_given_match']:.2%} class accuracy given a matched box."
    )


def annotate_frame(
    frame: np.ndarray,
    detections: list[dict],
    names: list[str],
    show_labels: bool,
) -> np.ndarray:
    output = frame.copy()
    for detection in detections:
        x1, y1, x2, y2 = detection["box"]
        cv2.rectangle(output, (x1, y1), (x2, y2), (40, 200, 40), 2)
        if not show_labels:
            continue
        label = f"{names[detection['class_id']]} {detection['cls_conf']:.2f}"
        (text_w, text_h), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
        )
        text_y = max(y1 - 4, text_h + 6)
        cv2.rectangle(
            output,
            (x1, text_y - text_h - 6),
            (x1 + text_w + 4, text_y + 4),
            (20, 20, 20),
            -1,
        )
        cv2.putText(
            output,
            label,
            (x1 + 2, text_y - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return output


def run_image(
    frame: np.ndarray,
    conf: float,
    detector,
    classifier,
    device,
    names,
    show_labels: bool,
) -> tuple[np.ndarray, list[dict], float]:
    started = time.perf_counter()
    detections = process_frame(detector, classifier, frame, device, conf)
    elapsed_ms = (time.perf_counter() - started) * 1000
    return annotate_frame(frame, detections, names, show_labels), detections, elapsed_ms


def crop_sign(frame: np.ndarray, detection: dict) -> np.ndarray:
    x1, y1, x2, y2 = detection["box"]
    crop = frame[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
    return crop if crop.size else frame


def show_detected_signs(
    frame: np.ndarray,
    detections: list[dict],
    names: list[str],
    context: str,
) -> None:
    if not detections:
        st.info("No traffic signs passed the selected detector threshold.")
        return

    st.subheader(f"Detected signs ({len(detections)})")
    columns = st.columns(min(4, len(detections)))
    for index, detection in enumerate(detections):
        col = columns[index % len(columns)]
        crop = crop_sign(frame, detection)
        x1, y1, x2, y2 = detection["box"]
        with col:
            st.image(
                cv2.cvtColor(crop, cv2.COLOR_BGR2RGB),
                caption=f"Sign {index + 1}",
                use_container_width=True,
            )
            st.markdown(f"**{names[detection['class_id']]}**")
            st.caption(
                f"Class ID: {detection['class_id']}  \n"
                f"Bounding box: {x1}, {y1}, {x2}, {y2}  \n"
                f"{context}"
            )
            st.progress(detection["cls_conf"], text=f"Classifier: {detection['cls_conf']:.1%}")
            st.progress(detection["det_conf"], text=f"Detector: {detection['det_conf']:.1%}")
            st.progress(detection["score"], text=f"Combined: {detection['score']:.1%}")


def box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


detector, classifier, device, names = load_models()

st.markdown(
    """
    <style>
    .block-container { max-width: 1180px; padding-top: 2rem; }
    [data-testid="stMetric"] {
        background: #111827;
        border: 1px solid #263244;
        border-radius: 12px;
        padding: 14px;
    }
    [data-testid="stMetricLabel"], [data-testid="stMetricValue"] { color: #f8fafc; }
    .status-pill {
        display: inline-block;
        padding: 5px 10px;
        border-radius: 999px;
        background: #e6f4ea;
        color: #166534;
        font-size: 0.82rem;
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Traffic Sign Intelligence")
st.markdown(
    '<span class="status-pill">Two-stage inference ready</span>',
    unsafe_allow_html=True,
)
st.write("Detect a German traffic sign, identify its 43-class category, and review confidence.")

tab_run, tab_metrics, tab_about = st.tabs(["Run inference", "Metrics", "About"])

with tab_run:
    source_tab = st.radio("Source", ["Image", "Webcam", "Video"], horizontal=True)

    left, right = st.columns([1, 3], gap="large")
    with left:
        conf = st.slider("Detector confidence", 0.05, 0.90, 0.25, 0.05)
        show_labels = st.toggle("Show labels", value=True)
        st.divider()
        st.caption(f"Inference device: **{device.type.upper()}**")
        st.caption("YOLOv8s + custom 43-class SignCNN")

    with right:
        if source_tab == "Image":
            uploaded = st.file_uploader(
                "Upload an image",
                type=["jpg", "jpeg", "png", "bmp", "webp"],
            )
            if uploaded is not None:
                frame = np.array(Image.open(uploaded).convert("RGB"))
                frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                annotated, detections, elapsed_ms = run_image(
                    frame, conf, detector, classifier, device, names, show_labels
                )
                st.image(
                    cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                    caption=f"{len(detections)} sign(s) detected in {elapsed_ms:.0f} ms",
                    use_container_width=True,
                )
                show_detected_signs(
                    frame,
                    detections,
                    names,
                    f"Inference time: {elapsed_ms:.0f} ms",
                )

        elif source_tab == "Webcam":
            camera_frame = st.camera_input("Capture a frame")
            if camera_frame is not None:
                frame = np.array(Image.open(camera_frame).convert("RGB"))
                frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                annotated, detections, elapsed_ms = run_image(
                    frame, conf, detector, classifier, device, names, show_labels
                )
                st.image(
                    cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                    caption=f"{len(detections)} sign(s) detected in {elapsed_ms:.0f} ms",
                    use_container_width=True,
                )
                show_detected_signs(
                    frame,
                    detections,
                    names,
                    f"Inference time: {elapsed_ms:.0f} ms",
                )

        else:
            video = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"])
            max_frames = st.slider("Maximum frames to inspect", 1, 300, 60, 10)
            if video is not None:
                with tempfile.NamedTemporaryFile(delete=False, suffix=Path(video.name).suffix) as tmp:
                    tmp.write(video.getbuffer())
                    video_path = tmp.name

                cap = cv2.VideoCapture(video_path)
                frame_slot = st.empty()
                progress = st.progress(0)
                frame_count = 0
                detection_count = 0
                unique_signs: list[dict] = []

                while cap.isOpened() and frame_count < max_frames:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    annotated, detections, _ = run_image(
                        frame, conf, detector, classifier, device, names, show_labels
                    )
                    detection_count += len(detections)
                    frame_count += 1
                    for detection in detections:
                        duplicate_index = None
                        for index, existing in enumerate(unique_signs):
                            if (
                                existing["detection"]["class_id"] == detection["class_id"]
                                and box_iou(
                                    existing["detection"]["box"],
                                    detection["box"],
                                ) >= 0.5
                            ):
                                duplicate_index = index
                                break
                        candidate = {
                            "detection": detection,
                            "crop": crop_sign(frame, detection),
                            "frame": frame_count,
                        }
                        if duplicate_index is None:
                            unique_signs.append(candidate)
                        elif detection["score"] > unique_signs[duplicate_index]["detection"]["score"]:
                            unique_signs[duplicate_index] = candidate
                    progress.progress(min(frame_count / max_frames, 1.0))
                    frame_slot.image(
                        cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                        use_container_width=True,
                    )

                cap.release()
                st.success(
                    f"Inspected {frame_count} frame(s); found {detection_count} sign detections."
                )
                if unique_signs:
                    st.subheader(f"Unique signs found ({len(unique_signs)})")
                    columns = st.columns(min(4, len(unique_signs)))
                    for index, item in enumerate(unique_signs):
                        detection = item["detection"]
                        with columns[index % len(columns)]:
                            st.image(
                                cv2.cvtColor(item["crop"], cv2.COLOR_BGR2RGB),
                                caption=f"First/strongest sample: frame {item['frame']}",
                                use_container_width=True,
                            )
                            st.markdown(f"**{names[detection['class_id']]}**")
                            x1, y1, x2, y2 = detection["box"]
                            st.caption(
                                f"Class ID: {detection['class_id']}  \n"
                                f"Frame: {item['frame']}  \n"
                                f"Bounding box: {x1}, {y1}, {x2}, {y2}"
                            )
                            st.progress(
                                detection["cls_conf"],
                                text=f"Classifier: {detection['cls_conf']:.1%}",
                            )
                            st.progress(
                                detection["det_conf"],
                                text=f"Detector: {detection['det_conf']:.1%}",
                            )
                            st.progress(
                                detection["score"],
                                text=f"Combined: {detection['score']:.1%}",
                            )
                else:
                    st.info("No traffic signs passed the selected detector threshold.")

with tab_metrics:
    st.subheader("Held-out model performance")
    show_metric_cards()

    col1, col2 = st.columns(2)
    with col1:
        matrix = ROOT / "runs" / "cls" / "confusion_matrix.png"
        if matrix.exists():
            st.image(str(matrix), caption="43 x 43 classifier confusion matrix", use_container_width=True)
    with col2:
        curves = ROOT / "runs" / "cls" / "plots" / "training_curves.png"
        if curves.exists():
            st.image(str(curves), caption="Classifier training curves", use_container_width=True)

with tab_about:
    st.subheader("Pipeline")
    st.code(
        "Image or video frame\n"
        "  -> YOLOv8s detector (GTSDB)\n"
        "  -> ROI-tight 48x48 crop\n"
        "  -> custom SignCNN (GTSRB, 43 classes)\n"
        "  -> box + class name + confidence",
        language="text",
    )
    st.markdown(
        """
        **Stage 1:** 300-image GTSDB held-out test  
        **Stage 2:** 12,630-image GTSRB official test  
        **Combined evaluation:** GTSDB held-out test through both trained models
        """
    )


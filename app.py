from __future__ import annotations

import hashlib
import json
import subprocess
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

from predict import process_frame, resolve_weights  # noqa: E402
from sign_cnn import load_sign_cnn  # noqa: E402
from tracking import summarize_tracks, track_detections  # noqa: E402

DET_WEIGHTS = ROOT / "runs" / "detect" / "final_B" / "weights" / "best.pt"
CLS_WEIGHTS = ROOT / "runs" / "cls" / "full" / "best.pt"
CLASS_NAMES_FILE = ROOT / "data" / "gtsrb_cls" / "class_names.json"
DET_RESULTS_FILE = ROOT / "runs" / "detect" / "final_results.json"
CLS_RESULTS_FILE = ROOT / "runs" / "cls" / "results.json"
COMBINED_RESULTS_FILE = ROOT / "runs" / "combined" / "results.json"

BOX_COLOR = (60, 255, 60)  # BGR, brighter green so boxes read on any scene
BOX_THICKNESS = 4


st.set_page_config(
    page_title="Traffic Sign Intelligence",
    page_icon="🚦",
    layout="wide",
)


@st.cache_resource
def load_models() -> tuple[YOLO, torch.nn.Module, torch.device, list[str]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detector = YOLO(str(resolve_weights(DET_WEIGHTS)))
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
    show_track_ids: bool = False,
) -> np.ndarray:
    output = frame.copy()
    for detection in detections:
        x1, y1, x2, y2 = detection["box"]
        cv2.rectangle(output, (x1, y1), (x2, y2), BOX_COLOR, BOX_THICKNESS)
        if not show_labels:
            continue
        label = f"{names[detection['class_id']]} {detection['cls_conf']:.2f}"
        if show_track_ids and "track_id" in detection:
            label += f"  #{detection['track_id']}"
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
                width="stretch",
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


def _count_frames(path: str) -> int:
    """Decode-count frames when CAP_PROP_FRAME_COUNT is unavailable."""
    cap = cv2.VideoCapture(path)
    count = 0
    try:
        while cap.read()[0]:
            count += 1
    finally:
        cap.release()
    return count


def video_key(data: bytes) -> str:
    """Stable identity for an uploaded video (content hash)."""
    return hashlib.sha256(data).hexdigest()


def analyze_video_pass(
    state: dict,
    targets: list[int],
    limit: int,
    conf: float,
    detector,
    classifier,
    device,
) -> None:
    """Run Stage 1+2 on the given frame indices; results are saved into state.

    Frames are decoded sequentially (targets may be sparse on a replay pass).
    Nothing is displayed per frame -- only a progress bar.
    """
    cap = cv2.VideoCapture(state["path"])
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {state['path']}")

    target_set = set(targets)
    progress = st.progress(0.0)
    status = st.empty()
    found = 0
    try:
        for index in range(limit):
            ok, frame = cap.read()
            if not ok:
                state.setdefault("readable", index)
                break
            if index in target_set:
                detections = process_frame(detector, classifier, frame, device, conf)
                state["results"][index] = detections
                found += len(detections)
            progress.progress(min((index + 1) / max(limit, 1), 1.0))
            status.caption(
                f"Frame {index + 1}/{limit} · {len(state['results'])} analyzed · "
                f"{found} detection(s) this pass"
            )
    finally:
        cap.release()
        progress.empty()
        status.empty()
    state["passes"] += 1


def _ffmpeg_exe() -> str | None:
    """Locate an ffmpeg binary for browser-playable H.264 output."""
    import shutil

    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def render_video(
    state: dict,
    names: list[str],
    show_labels: bool,
    limit: int,
    tracks: list[dict] | None = None,
    include_unconfirmed: bool = False,
) -> bytes:
    """Draw the saved per-frame results onto the source video -> mp4 bytes.

    Frames are piped to ffmpeg (H.264/yuv420p) so browsers can play the
    result; falls back to OpenCV's mp4v writer if ffmpeg is unavailable.
    Unless include_unconfirmed is set, only confirmed tracks are drawn --
    single-frame sightings (likely false positives) stay off the video.
    """
    confirmed_ids = (
        {t["id"] for t in tracks if t["confirmed"]} if tracks is not None else None
    )
    cap = cv2.VideoCapture(state["path"])
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    fps = fps if 1 <= fps <= 240 else 25.0

    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        out_path = Path(tmp.name)
    out_path.unlink(missing_ok=True)  # let the writer create it fresh

    ffmpeg = _ffmpeg_exe()
    proc = None
    writer = None
    width = height = None

    def ensure_sink(frame: np.ndarray) -> None:
        nonlocal proc, writer, width, height
        if width is not None:
            return
        height, width = frame.shape[:2]
        if ffmpeg:
            proc = subprocess.Popen(
                [
                    ffmpeg, "-y", "-loglevel", "error",
                    "-f", "rawvideo", "-pix_fmt", "bgr24",
                    "-s", f"{width}x{height}", "-r", f"{fps:g}",
                    "-i", "-",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart",
                    str(out_path),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        else:
            writer = cv2.VideoWriter(
                str(out_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (width, height),
            )

    try:
        for index in range(limit):
            ok, frame = cap.read()
            if not ok:
                break
            ensure_sink(frame)
            detections = state["results"].get(index)
            if detections and confirmed_ids is not None and not include_unconfirmed:
                detections = [
                    d for d in detections if d.get("track_id") in confirmed_ids
                ]
            annotated = (
                annotate_frame(
                    frame, detections, names, show_labels, show_track_ids=True
                )
                if detections
                else frame
            )
            if proc is not None:
                proc.stdin.write(annotated.tobytes())
            else:
                writer.write(annotated)
    finally:
        cap.release()
        if proc is not None:
            proc.stdin.close()
            proc.wait()
        if writer is not None:
            writer.release()

    if not out_path.exists():
        return b""
    data = out_path.read_bytes()
    out_path.unlink(missing_ok=True)
    return data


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
                    width="stretch",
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
                    width="stretch",
                )
                show_detected_signs(
                    frame,
                    detections,
                    names,
                    f"Inference time: {elapsed_ms:.0f} ms",
                )

        else:
            video = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"])
            analyse_all = st.toggle(
                "Analyse every frame",
                value=False,
                help="Ignore the frame limit and process the whole video.",
            )
            max_frames = st.slider(
                "Maximum frames to inspect",
                1,
                300,
                60,
                10,
                disabled=analyse_all,
                help="Disabled while 'Analyse every frame' is on.",
            )
            show_unconfirmed = st.checkbox(
                "Show single-frame detections on video",
                value=False,
                help="Draw boxes for sightings seen in only one frame — "
                     "usually false positives. Hidden by default.",
            )

            if video is not None:
                data = video.getvalue()
                key = video_key(data)
                state = st.session_state.get("video_state")

                if state is None or state["key"] != key:
                    # New/different video -> fresh results (only invalidation reason).
                    if state is not None:
                        Path(state["path"]).unlink(missing_ok=True)
                    with tempfile.NamedTemporaryFile(
                        delete=False, suffix=Path(video.name).suffix
                    ) as tmp:
                        tmp.write(data)
                    state = {
                        "key": key,
                        "path": tmp.name,
                        "results": {},   # frame index -> detections ([] = no sign found)
                        "tracks": [],    # linked sign tracks (recomputed per rerun)
                        "passes": 0,
                        "sig": None,
                        "video_bytes": b"",
                    }
                    st.session_state.video_state = state

                probe = cv2.VideoCapture(state["path"])
                if not probe.isOpened():
                    st.error("Could not open the uploaded video.")
                    st.stop()
                total = int(probe.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                probe.release()
                if analyse_all:
                    if total <= 0:
                        total = _count_frames(state["path"])  # rare: count by decoding
                    limit = total
                else:
                    limit = min(max_frames, total) if total > 0 else max_frames
                limit = min(limit, state.get("readable", limit))

                # First pass runs automatically on a new video.
                if state["passes"] == 0 and limit > 0:
                    st.caption(
                        f"First pass: analysing {limit} frame(s); "
                        "results are saved silently."
                    )
                    analyze_video_pass(
                        state, list(range(limit)), limit, conf, detector, classifier, device
                    )
                    limit = min(limit, state.get("readable", limit))

                # Replay: frames with no sign saved (never analysed, or none found).
                targets = [i for i in range(limit) if not state["results"].get(i)]
                never_analysed = sum(1 for i in targets if i not in state["results"])
                signless = len(targets) - never_analysed
                if not targets:
                    button_label = "Replay — nothing to re-check"
                elif never_analysed and signless:
                    button_label = (
                        f"Replay — analyse {len(targets)} frame(s) "
                        f"({never_analysed} new, {signless} without a sign)"
                    )
                elif never_analysed:
                    button_label = f"Replay — analyse {never_analysed} new frame(s)"
                else:
                    button_label = f"Replay — re-check {signless} frame(s) without a sign"
                replay_col, _ = st.columns([1, 2])
                with replay_col:
                    replay = st.button(
                        button_label,
                        disabled=not targets,
                        width="stretch",
                    )
                if not targets and state["passes"] > 0:
                    st.caption(
                        "Every analysed frame already contains a sign — nothing left to re-check."
                    )

                if replay:
                    analyze_video_pass(
                        state, targets, limit, conf, detector, classifier, device
                    )
                    limit = min(limit, state.get("readable", limit))

                if state["passes"] > 0:
                    # Link detections across frames -> one track per physical sign.
                    tracks = track_detections(state["results"])
                    state["tracks"] = tracks

                    # Re-render only when results or drawing options changed.
                    sig = (state["passes"], limit, show_labels, show_unconfirmed)
                    if state["sig"] != sig:
                        with st.spinner("Rendering annotated video..."):
                            state["video_bytes"] = render_video(
                                state, names, show_labels, limit,
                                tracks, show_unconfirmed,
                            )
                        state["sig"] = sig

                    if state["video_bytes"]:
                        st.video(state["video_bytes"])

                    analyzed = len(state["results"])
                    with_signs = sum(1 for d in state["results"].values() if d)
                    total_dets = sum(len(d) for d in state["results"].values())

                    cols = st.columns(4)
                    cols[0].metric("Passes", state["passes"])
                    cols[1].metric("Frames analysed", analyzed)
                    cols[2].metric("Frames with a sign", with_signs)
                    cols[3].metric("Total detections", total_dets)
                    st.caption(
                        "Saved frame results are kept between passes; Replay only re-runs "
                        "frames where no sign was found. The confidence slider applies to "
                        "future passes only."
                    )

                    rows = summarize_tracks(tracks, names)
                    confirmed = [r for r in rows if r["Status"] == "Confirmed"]
                    filtered = [r for r in rows if r["Status"] != "Confirmed"]
                    if confirmed:
                        st.subheader(
                            f"Signs found ({len(confirmed)} physical sign(s))"
                        )
                        st.dataframe(confirmed, width="stretch", hide_index=True)
                        if filtered:
                            with st.expander(
                                f"{len(filtered)} single-frame sighting(s) hidden "
                                "(seen in one frame only — likely false positives)"
                            ):
                                st.dataframe(filtered, width="stretch", hide_index=True)
                        st.caption(
                            "One row per physical sign, linked across frames. "
                            "Sightings seen in a single frame are hidden by default."
                        )
                    elif filtered:
                        st.info(
                            f"{len(filtered)} single-frame sighting(s) so far — none "
                            "has been seen in two frames yet. Lower the confidence "
                            "slider and press Replay to re-check."
                        )
                    else:
                        st.info(
                            "No traffic signs passed the selected detector threshold yet. "
                            "Lower the confidence slider and press Replay to re-check."
                        )

with tab_metrics:
    st.subheader("Held-out model performance")
    show_metric_cards()

    col1, col2 = st.columns(2)
    with col1:
        matrix = ROOT / "runs" / "cls" / "confusion_matrix.png"
        if matrix.exists():
            st.image(str(matrix), caption="43 x 43 classifier confusion matrix", width="stretch")
    with col2:
        curves = ROOT / "runs" / "cls" / "plots" / "training_curves.png"
        if curves.exists():
            st.image(str(curves), caption="Classifier training curves", width="stretch")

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


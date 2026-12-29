"""Turn saved per-frame detections into persistent tracks (one per physical sign).

Pure bookkeeping over results the detector already produced -- no extra model
inference, so it fits the cached-results/replay video workflow. Walks the
analysed frames in order and links detections across frames:

* a detection matching an active track (same class, overlapping or nearby box)
  inherits that track's id;
* a detection matching nothing starts a new id;
* a track unseen for more than MAX_GAP frames is retired, so a much later
  sighting becomes a new track.

A track seen in exactly one frame is flagged confirmed=False. Real signs
persist across frames while background false positives tend to appear once,
so callers use the flag to filter single-frame sightings out of summaries
and overlays.
"""

from __future__ import annotations

import math

MAX_GAP = 3        # frames a track may vanish (detection flicker) and return
IOU_THRESH = 0.3   # overlap needed to call two boxes the same sign
NEAR_FACTOR = 2.0  # proximity fallback: centre distance <= 2x larger box size


def _iou(a: tuple, b: tuple) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix = max(0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def _match_score(a: tuple, b: tuple) -> float:
    """0 = different signs; higher = better match (IoU beats proximity)."""
    iou = _iou(a, b)
    if iou >= IOU_THRESH:
        return 1.0 + iou
    acx, acy = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    bcx, bcy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    dist = math.hypot(acx - bcx, acy - bcy)
    scale = max(a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1])
    if scale > 0 and dist <= NEAR_FACTOR * scale:
        return 0.5 * (1.0 - dist / (NEAR_FACTOR * scale))  # in (0, 0.5]
    return 0.0


def track_detections(results: dict[int, list[dict]]) -> list[dict]:
    """Link per-frame detections into tracks; mutates each detection with a
    ``track_id`` key and returns tracks sorted by first sighting.

    ``results`` maps analysed frame index -> detections from process_frame.
    Missing indices (not yet analysed) are simply skipped.
    """
    tracks: list[dict] = []
    active: list[dict] = []
    next_id = 1

    for index in sorted(results):
        dets = results[index]
        # Candidate links between active tracks and this frame's detections.
        pairs: list[tuple[float, int, int]] = []
        for ti, track in enumerate(active):
            if index - track["last_seen"] > MAX_GAP:
                continue  # retired: too long unseen to be the same sign
            for di, det in enumerate(dets):
                if det["class_id"] != track["class_id"]:
                    continue
                score = _match_score(track["last_box"], tuple(det["box"]))
                if score > 0:
                    pairs.append((score, ti, di))
        pairs.sort(key=lambda p: -p[0])

        used_tracks: set[int] = set()
        used_dets: set[int] = set()
        for score, ti, di in pairs:
            if ti in used_tracks or di in used_dets:
                continue
            used_tracks.add(ti)
            used_dets.add(di)
            track = active[ti]
            det = dets[di]
            track["frames"].append(index)
            track["last_seen"] = index
            track["last_box"] = tuple(det["box"])
            track["best"] = max(track["best"], det["cls_conf"])
            det["track_id"] = track["id"]

        for di, det in enumerate(dets):
            if di in used_dets:
                continue
            track = {
                "id": next_id,
                "class_id": det["class_id"],
                "frames": [index],
                "last_seen": index,
                "last_box": tuple(det["box"]),
                "best": det["cls_conf"],
            }
            next_id += 1
            tracks.append(track)
            active.append(track)
            det["track_id"] = track["id"]

        active = [t for t in active if index - t["last_seen"] <= MAX_GAP]

    for track in tracks:
        track["first"] = track["frames"][0]
        track["last"] = track["frames"][-1]
        track["seen"] = len(track["frames"])
        track["confirmed"] = track["seen"] >= 2
    tracks.sort(key=lambda t: (t["first"], t["id"]))
    return tracks


def summarize_tracks(tracks: list[dict], names: list[str]) -> list[dict]:
    """One summary row per physical sign (confirmed tracks first)."""
    rows = []
    for track in tracks:
        rows.append(
            {
                "Track": track["id"],
                "Sign": names[track["class_id"]],
                "Frames seen": track["seen"],
                "First frame": track["first"] + 1,
                "Last frame": track["last"] + 1,
                "Best classifier conf": f"{track['best']:.1%}",
                "Status": "Confirmed" if track["confirmed"] else "Single-frame",
            }
        )
    rows.sort(
        key=lambda r: (
            r["Status"] != "Confirmed",
            -r["Frames seen"],
            r["First frame"],
        )
    )
    return rows

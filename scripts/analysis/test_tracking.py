"""Unit tests for scripts/inference/tracking.py (no model, no GPU).

Usage (from the repo root):
  python scripts/analysis/test_tracking.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "inference"))

from tracking import MAX_GAP, summarize_tracks, track_detections  # noqa: E402

FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    status = "ok  " if condition else "FAIL"
    print(f"  [{status}] {name}" + (f"  ({detail})" if detail and not condition else ""))
    if not condition:
        FAILURES.append(name)


def det(box, class_id=0, cls_conf=0.9):
    return {"box": tuple(box), "det_conf": 0.8, "class_id": class_id,
            "cls_conf": cls_conf, "score": 0.8 * cls_conf}


def moving_sign():
    """A sign drifting 4 px/frame for 12 frames (dashcam-style)."""
    return {i: [det((100 + 4 * i, 200, 140 + 4 * i, 240))] for i in range(12)}


print("case 1: sign drifting across 12 frames -> one confirmed track")
results = moving_sign()
tracks = track_detections(results)
check("one track", len(tracks) == 1, f"got {len(tracks)}")
check("confirmed", tracks and tracks[0]["confirmed"])
check("covers all frames", tracks and tracks[0]["seen"] == 12,
      f"seen {tracks[0]['seen'] if tracks else '?'}")
check("ids stamped on detections",
      tracks and all(d.get("track_id") == tracks[0]["id"]
                     for ds in results.values() for d in ds))

print("case 2: detection flicker (gap <= MAX_GAP) stays one track")
results = {i: [det((500, 300, 540, 340))] for i in (0, 2, 4)}
tracks = track_detections(results)
check("one track", len(tracks) == 1, f"got {len(tracks)}")
check("confirmed", tracks and tracks[0]["confirmed"])

print("case 3: isolated single-frame detection -> unconfirmed")
tracks = track_detections({7: [det((10, 10, 50, 50))]})
check("one track", len(tracks) == 1)
check("unconfirmed", tracks and not tracks[0]["confirmed"])

print("case 4: same spot but different class -> two tracks")
tracks = track_detections({0: [det((100, 100, 140, 140), class_id=1)],
                           1: [det((100, 100, 140, 140), class_id=9)]})
check("two tracks", len(tracks) == 2, f"got {len(tracks)}")

print("case 5: reappears after gap > MAX_GAP -> two tracks")
gap = MAX_GAP + 2
tracks = track_detections({0: [det((100, 100, 140, 140))],
                           gap: [det((100, 100, 140, 140))]})
check("two tracks", len(tracks) == 2, f"got {len(tracks)}")

print("case 6: two same-class signs side by side keep separate ids")
tracks = track_detections({
    0: [det((100, 100, 140, 140)), det((300, 100, 340, 140))],
    1: [det((104, 100, 144, 140)), det((304, 100, 344, 140))],
})
check("two tracks", len(tracks) == 2, f"got {len(tracks)}")
check("both confirmed", all(t["confirmed"] for t in tracks))
check("distinct ids", len({t["id"] for t in tracks}) == 2)

print("case 7: summarize -> confirmed rows first, status column present")
results = moving_sign()
results[42] = [det((5, 5, 45, 45), class_id=3)]  # unrelated single-frame sighting
tracks = track_detections(results)
rows = summarize_tracks(tracks, ["x"] * 43)
check("two rows", len(rows) == 2, f"got {len(rows)}")
check("confirmed listed first", rows[0]["Status"] == "Confirmed")
check("single-frame listed last", rows[-1]["Status"] == "Single-frame")
check("unique track ids", len({t["id"] for t in tracks}) == len(tracks))
check("row fields", {"Track", "Sign", "Frames seen", "First frame",
                     "Last frame", "Best classifier conf", "Status"}
      <= set(rows[0]))

print("case 8: unanalysed middle frames are tolerated within MAX_GAP")
tracks = track_detections({0: [det((100, 100, 140, 140))],
                           MAX_GAP: [det((100, 100, 140, 140))]})  # 1..2 missing
check("one track across unanalysed gap", len(tracks) == 1, f"got {len(tracks)}")
check("confirmed", tracks and tracks[0]["confirmed"])

if FAILURES:
    print(f"\nFAILED: {len(FAILURES)} case(s): {FAILURES}")
    sys.exit(1)
print("\nAll tracking tests passed.")

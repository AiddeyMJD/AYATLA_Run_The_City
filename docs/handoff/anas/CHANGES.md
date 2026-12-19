# Code changes — Anas (YOLO object detection & tracking)

The actual files are in `source/` next to this document. Copy them into `RUN - The City AYATLA/` and overwrite the old versions.

## New files

| File | Purpose |
|---|---|
| `RUN - The City AYATLA/yolo_tracker.py` | YOLO26n + ByteTrack wrapper: detect, classify, bbox, confidence, track IDs, trajectories, hub payload, debug draw |

## Modified files

| File | Change |
|---|---|
| `RUN - The City AYATLA/vision.py` | Shared-camera YOLO loop; `--no-yolo` / `--yolo-model`; emit `objects`; overlay; optional YOLO `object_power_up` |
| `RUN - The City AYATLA/hub.py` | Added `"objects"` to `FORWARDED` so game / future clients receive tracks |
| `RUN - The City AYATLA/requirements.txt` | Added `ultralytics>=8.3.0` |
| `RUN - The City AYATLA/VISION_README.md` | Documented YOLO flags and `objects` schema |

## Not changed (intentionally)

- `game.py` — still consumes existing gestures; does not need YOLO to run
- MediaPipe / DollarPy / zone / squat / jump / thumbs-up logic — preserved
- No Unity AR, no $1 recognizer, no second webcam

## Runtime flags

```text
python vision.py                  # YOLO on (default)
python vision.py --no-yolo        # MediaPipe only
python vision.py --yolo-model yolo26n.pt
python vision.py --enable-object  # also keep HSV power-up detector
python vision.py --no-hub         # print JSON lines (good for demos)
```

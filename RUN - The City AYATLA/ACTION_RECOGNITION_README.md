# Phase IV — $1 Action Recognition (Skeleton & Object)

Owner: **Youssef Gamal** (ID: `248753`) · Branch: `feature/action-recognition`  
Integration Lead: **Tiko** · YOLO Object Tracking Partner: **Anas**

---

## 1. Audit of Existing Codebase (Before Phase IV Changes)

| Component | Before Phase IV | Satisfied `$1` Requirement? |
|---|---|---|
| `vision.py` → `BodyGestureDetector` | Uses `dollarpy==0.1.1` (**$P point-cloud recognizer**, unordered), loading only `jump.json`. | **No** — `$P` is unordered point-cloud matching, not the `$1` unistroke recognizer. |
| `vision.py` → `ZoneTracker` / `SquatLine` / `HandsUpLine` | Camera-third lanes, head-below-30% squat, both-hands-above-30% jump. | Preserved intact (normal gameplay unchanged). |
| `vision.py` → `HandGestureDetector` / `HoldXDetector` | Rule-based + `hand v1` / `x-pose v1` nearest-neighbor samples. | Preserved intact. |
| `vision.py` → `ObjectPowerUpDetector` | Static HSV bright-yellow blob area detector (opt-in `--enable-object`). | **No** — detects color presence only, no object trajectory or `$1` matching. |
| `common.py` / `hub.py` | Roles: `vision`, `bluetooth`, `game`. No `object_track` or `action` message types. | Extended backward-compatibly. |

---

## 2. Files Added and Modified

### Newly Created Files
- `dollar1_recognizer.py` — Pure-Python (stdlib-only) **$1 Unistroke Recognizer** (Wobbrock, Wilson, & Li, 2007), plus:
  - **Part A**: `SkeletonActionRecognizer` (shoulder-normalized landmark trajectory extraction, rolling buffers, stream-scoped `$1` matching, confidence gating, cooldown).
  - **Part B**: `ObjectTrajectoryTracker` and `parse_object_track_message` (multi-object `track_id` buffers, normalized or pixel coordinates, centroid or bounding box, idle segmentation, class-independent pattern matching).
  - Canonical template generators and JSON serialization (`save_json` / `load_json`).
- `action_recognizer.py` — Standalone service & demo CLI:
  - `--mode hub` — Subscribes to `object_track` messages from Anas's YOLO tracker and publishes `action` messages.
  - `--mode demo-skeleton` — Pipeline trace + real leave-one-out cross-validation (LOO-CV) on AYATLA's recorded MediaPipe Pose templates.
  - `--mode demo-object` — Simulated YOLO track stream demo proving pattern recognition is independent of object class (add `--draw` for interactive OpenCV mouse canvas).
  - `--mode record-object` — Interactive OpenCV mouse canvas to record new object-motion templates.
- `templates/dollar1_skeleton.json` — 35 real human MediaPipe Pose unistroke trajectories derived from `templates/{jump,squat,lean_left,lean_right}.json` (after filtering `path_length >= 0.65` shoulder widths).
- `templates/dollar1_object.json` — 8 canonical reference object-motion templates (`obj_swipe_left`, `obj_swipe_right`, `obj_swipe_up`, `obj_swipe_down`, `obj_circle_cw`, `obj_circle_ccw`, `obj_zigzag`, `obj_check`).
- `test_dollar1.py` — 12 automated unit and end-to-end hub integration tests (stdlib-only).
- `ACTION_RECOGNITION_README.md` — This guide.

### Modified Files (Minimal, Backward-Compatible)
- `common.py` — Added `ACTION_SOURCES` and `ACTION_NAMES` constants (existing `CONTEXTS`, `GESTURES`, `DEFAULT_SETTINGS` unchanged).
- `hub.py` — Added `"object_tracker"` and `"action_recognizer"` to `ROLES`; added `"object_track"` and `"action"` to `FORWARDED`.
- `vision.py` — Integrated `SkeletonActionRecognizer` reusing the existing `UpperBodyFeatures` output (zero extra MediaPipe inference). Emits non-interfering `{"type": "action", ...}` telemetry without modifying any `{"type": "gesture"}` gameplay messages. Added `--no-dollar1` and `--dollar1-skeleton-templates` CLI flags, plus an `Action:` status line in the debug overlay.

### Untouched Files
- `game.py`, `context_manager.py`, `bluetooth_id.py`, `record_templates.py`,  `templates/{jump,squat,lean_left,lean_right}.json`, `requirements.txt`.

---

## 3. Dependencies & Installation

`dollar1_recognizer.py`, `action_recognizer.py` (except `--draw` / `record-object`), and `test_dollar1.py` require **no new third-party packages** — only the Python standard library (`>= 3.10`).

- For full runtime (`vision.py`, `game.py`, `bluetooth_id.py`, and `--draw` canvas), use the existing `Setup.bat` or `requirements.txt` inside `.venv` (Python 3.10–3.12).

---

## 4. Contract with Anas (YOLO Object Detection & Tracking)

Anas's YOLO process connects to the AYATLA hub (`127.0.0.1:5000`, newline-delimited JSON):

1. Handshake:
   ```json
   {"type": "hello", "role": "object_tracker"}
   ```
2. Send either a **single-object** message per detection:
   ```json
   {
     "type": "object_track",
     "track_id": 7,
     "label": "bottle",
     "x": 0.42,
     "y": 0.35,
     "coord_space": "normalized",
     "confidence": 0.91,
     "timestamp": 1734610000.12
   }
   ```
   OR a **batched per-frame** message (pixel `bbox` is automatically converted to normalized centroid):
   ```json
   {
     "type": "object_track",
     "frame_width": 1280,
     "frame_height": 720,
     "timestamp": 1734610000.12,
     "tracks": [
       {"track_id": 7, "label": "bottle", "bbox": [480, 210, 560, 390], "confidence": 0.91}
     ]
   }
   ```
   - `track_id` must stay persistent across frames (e.g., from ByteTrack/BoT-SORT inside Ultralytics YOLO).
   - `label` is stored as metadata only; `$1` classification uses **only** `(x, y)` trajectory geometry.
   - `timestamp` should be monotonic or Unix seconds.
   - Pixel coordinates require `frame_width` and `frame_height`.

3. Output published by `action_recognizer.py` (and by `vision.py` for skeleton):
   ```json
   {
     "type": "action",
     "recognizer": "dollar1",
     "source": "object",
     "name": "obj_circle_cw",
     "score": 0.977,
     "distance": 4.05,
     "threshold": 0.72,
     "accepted": true,
     "landmark": null,
     "track_id": 7,
     "object_label": "bottle",
     "raw_points": 48,
     "resampled_points": 64,
     "path_length": 1.38,
     "duration": 1.55,
     "timestamp": 1734610002.01
   }
   ```

**Dependency on Anas:** Live webcam YOLO-to-`$1` evaluation depends on Anas's tracker emitting `object_track` messages with stable `track_id`s. Until merged, `--mode demo-object` and `test_dollar1.py` simulate that exact wire contract.

---

## 5. Testing & Demonstration Instructions

Run from inside `RUN - The City AYATLA/`:

```powershell
# 1. Existing hub regression tests
python test_hub.py

# 2. New $1 algorithm, skeleton, object, and hub-relay tests
python test_dollar1.py

# 3. Part A demo (pipeline trace + real LOO-CV on recorded MediaPipe samples)
python action_recognizer.py --mode demo-skeleton

# 4. Part B demo (simulated YOLO object tracks proving class-independent pattern matching)
python action_recognizer.py --mode demo-object

# 5. Optional live interactive mouse canvas (requires OpenCV from .venv)
python action_recognizer.py --mode demo-object --draw
python action_recognizer.py --mode record-object

# 6. Live multi-process run with hub
python hub.py
python action_recognizer.py --mode hub
python vision.py                      # emits both existing gestures and $1 'action' telemetry
```

---

## 6. Actual Measured Verification Results

> **Note:** All results below were measured directly by executing `test_hub.py`, `test_dollar1.py`, and `action_recognizer.py` on December 19, 2026 (Python 3.12.10). No live YOLO tracks or webcam sessions were run in this environment.

- `test_hub.py`: **5/5 tests passed** (`0.185s`).
- `test_dollar1.py`: **12/12 tests passed** (`0.339s`).
- **Part A — Real Recorded MediaPipe Pose LOO-CV** (`templates/{jump,squat,lean_left,lean_right}.json`, `N=64`, `size=250.0`, `rotation_invariant=False`, `uniform_scale=True`, `angle_range=±15°`, `threshold=0.75`):
  - **Unfiltered (`min_path=0.25`, 39 trajectories):** Top-1 unthresholded **37/39 (94.9%)**; accepted & correct **31/39 (79.5%)**; mean score on correct matches **0.9095**. Two misclassifications were traced to anomalous recordings in the legacy folder: `lean_left #2` (`net_x = +0.34`, rightward movement) and `squat #6` (`net_y = -0.28`, upward recovery).
  - **Filtered (`min_path=0.65`, 35 trajectories, saved in `templates/dollar1_skeleton.json`):** Top-1 unthresholded **35/35 (100.0%)**; accepted & correct **30/35 (85.7%)**; mean score on correct matches **0.9226**. Five `jump` recordings scored below `0.75` because the user lowered their arms mid-recording, altering the trajectory shape relative to upward-only jumps.
- **Part B — Simulated YOLO `object_track` Pipeline Demo** (synthetic Gaussian jitter `σ=0.008`, shifted & scaled): **10/10** scenarios matched correctly across same-class/different-pattern and different-class/same-pattern checks (scores `0.955–0.983`). These are **pipeline sanity checks**, not real-world YOLO detection/tracking accuracy.

---

## 7. Integration Instructions for Tiko

1. Note: the provided workspace was an extracted ZIP (no `.git` folder). Copy/apply these files onto branch `feature/action-recognition` in the GitHub repo (`https://github.com/AiddeyMJD/AYATLA_Run_The_City.git`).
2. Modified files to merge carefully: `common.py`, `hub.py`, `vision.py`.
3. New files to add: `dollar1_recognizer.py`, `action_recognizer.py`, `test_dollar1.py`, `templates/dollar1_skeleton.json`, `templates/dollar1_object.json`, `ACTION_RECOGNITION_README.md`.
4. Include run_ayatla.py in the merge. AYATLA.bat starts the object action service automatically. Start the external tracker separately and use Unix timestamps in seconds. Avoid starting a second recognizer. The manual commands above are for standalone testing.
5. To map `$1` object actions (e.g., `obj_circle_cw` → Shield power-up) into `game.py`, subscribe to `t == "action"` in `Game.handle_message()`. Currently kept decoupled so normal gameplay is unaffected during integration testing.
6. Verify after merging: run `python test_hub.py` and `python test_dollar1.py`.

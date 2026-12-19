# Gaze tracking, heatmap and gaze-adaptive HUD (Phase IV)

Branch: `feature/gaze-tracking` · Owner: Abdo · Grading item: *Gaze Tracking Heatmap & Adaptive interface (2 marks)*

Webcam only, no eye-tracking hardware, **no second camera stream**: gaze runs inside
`vision.py` on the frame that Pose and Hands already use. Gaze never sends a gesture and never
triggers a game action; it only changes how the PLAYING screen is presented and is recorded for
heatmaps.

## 1. Files

| File | Status | What it does |
|---|---|---|
| `gaze.py` | new | Face crop from Pose → Face Mesh + iris → features → confidence → calibration (9 + 4 dots) → ridge regression → One Euro smoothing → hub messages |
| `adaptation.py` | new | `AdaptationArbiter` (who may change which part of the UI) + `GazeAdaptation` (glanceable HUD, eyes-on-road cue) |
| `gaze_heatmap.py` | new | `GazeRecorder` (CSV log, per-run heatmap PNG + summary JSON) and an offline CLI that regenerates / merges heatmaps |
| `test_gaze.py` | new | 22 tests (maths, calibration, confidence, filter, arbiter, adaptation, heatmap, hub routing, Face Mesh on a real photo) |
| `GAZE_README.md` | new | this file |
| `vision.py` | modified | creates one `GazeTracker`, feeds it the shared frame + Pose landmarks, forwards `gaze_command`; flags `--no-gaze`, `--gaze-every N`, `--no-gaze-validation` |
| `game.py` | modified | `GAZE_CALIBRATION` screen, gaze message handling, adaptive HUD + cue drawing, heatmap export, keys F2/F3/F4, flags `--gaze-adaptation on/off`, `--participant`, `--mouse-gaze`, `--no-gaze`; also fixes an existing crash in `--no-hub` mode (help bar `rrect` arguments were swapped) |
| `hub.py` | modified | forwards `gaze`, `gaze_calibration`, `gaze_status`, `gaze_command`; drops calibration progress outside `GAZE_CALIBRATION`; does not log the 15 Hz gaze messages |
| `common.py` | modified | new context `GAZE_CALIBRATION` |
| `run_ayatla.py` | modified | passes `--no-gaze`, `--gaze-adaptation`, `--participant` |
| `content/screens.json` | modified | text, hints and gesture map of the `GAZE_CALIBRATION` screen |

## 2. Dependencies

**No new packages.** Face Mesh (with iris refinement) is part of the pinned `mediapipe==0.10.21`;
`numpy`, `opencv-contrib-python` and `pygame` are already in `requirements.txt`.
Optional, tests only: `scikit-image` (provides the public-domain test photograph used by the two
Face Mesh tests; they are skipped without it).

## 3. Install

Nothing extra: `Setup.bat` (or `python -m pip install -r requirements.txt` in `.venv`) as before.

## 4. Run

```bash
python run_ayatla.py                          # gaze on, adaptive HUD on
python run_ayatla.py --participant P03        # label the gaze logs for an experiment
python run_ayatla.py --gaze-adaptation off    # BASELINE: gaze recorded, interface unchanged
python run_ayatla.py --no-gaze                # gaze completely off (original behaviour)
python game.py --no-hub --mouse-gaze          # no camera: mouse = SIMULATED gaze (demo/testing)
```

Press **F11** for full screen **before** the gaze calibration: gaze is mapped to the game canvas,
so the window must not move or change size after calibrating.

Keys (experimenter only; players stay hands-free): **F2** recalibrate gaze · **F3** live heatmap
overlay · **F4** reset the current heatmap.

## 5. Calibration (about 25 s)

1. After the normal body calibration the game opens **GAZE_CALIBRATION** automatically (only
   when vision reports that gaze is available).
2. The player stays where they play, keeps the head still and **looks at each dot**. A ring
   shrinks onto the dot (0.9 s, not recorded: the eyes need time to land), then the dot fills
   (1.1 s, recorded). If blinks or a lost face leave fewer than 8 usable frames, the dot stays up
   to 1.5 s longer, then it is skipped.
3. Nine **calibration** dots (centre, corners, edge midpoints) fit the model; four
   **validation** dots (not used for fitting) measure the real accuracy.
4. The result screen shows quality and error: *good* ≤ 8 % of the screen width, *fair* ≤ 15 %,
   *poor* > 15 %. The HUD adapts **only if the error is ≤ 15 %**; otherwise gaze is still
   recorded for the heatmap but the interface stays unchanged.
5. **OK sign** = calibrate again, **open palm** = continue (automatic after 6 s on success).
6. Every calibration is saved to `logs/gaze/calibration_<time>_<profile>.json` (raw features,
   targets, model, errors) - this is the accuracy evidence for the paper.

Tips: light from the front (not a window behind the player), face the screen, glasses with
strong reflections reduce accuracy, recalibrate (F2) if the player moves to another spot.

## 6. How it works

**Estimation (`gaze.py`)**

| Step | Detail |
|---|---|
| 0 Face crop | Box around the head from the Pose nose/eyes/ears (side = max(2.4 × ear distance, 5 × eye distance)), smoothed, resized to 320 × 320. Needed: at play distance the face is too small for Face Mesh's short-range detector on the full 1280 × 720 frame (`test_pose_guided_crop_finds_small_face`). |
| 1 Landmarks | MediaPipe Face Mesh, `refine_landmarks=True` → 478 points incl. iris 468-477, mapped back to camera pixels. |
| 2 Features | Iris centre vs. eye corners along the inter-ocular axis, in eye widths (h, v; both eyes, weighted by eye size) + head yaw (nose vs. cheeks) and pitch (nose vs. eye line / chin). |
| 3 Confidence | eye openness (blink → 0) × eye size in pixels × left/right agreement × distance of the head pose from the calibration pose. Frames below 0.30 are not used. |
| 4 Mapping | Standardised features → [1, z, z², 3 interactions] → ridge regression to canvas (x, y). λ chosen by leave-one-target-out cross-validation; validation dots give the reported error. |
| 5 Smoothing | One Euro filter (min cut-off 0.8 Hz, β 0.4); last estimate kept 0.4 s through blinks, then `valid:false`. |
| Output | `{"type":"gaze","x":..,"y":..,"conf":..,"valid":..}` at 15 Hz, only in PLAYING and the menus, only with a model. |

**Adaptation (`adaptation.py`)** - PLAYING only, never on low-confidence gaze:

* **Glanceable HUD:** looking at the road for 1 s fades the four HUD panels to 45 % opacity;
  looking up at the HUD strip for 0.25 s brings them back to 100 % and highlights the panel
  nearest the gaze (kept 1.2 s after the gaze leaves). A stored/active power-up never drops
  below 80 %.
* **Eyes-on-road cue:** if the gaze has been off the road (HUD, live panel, edges, off screen)
  for 0.35 s while an obstacle in the player's lane is ≤ 1.4 s away, the obstacle's lane pulses
  and an **EYES ON THE ROAD** badge appears at the gaze point with a line to the obstacle. It
  ends when the gaze is back on the road for 0.2 s (the return latency is logged), when the
  obstacle passes, or at a crash. 2 s cool-down.
* Coarse areas only (HUD strip, road, live panel, periphery, off screen) because webcam gaze
  error is a large fraction of the screen.

## 7. Heatmaps and experiment evidence (`logs/gaze/`)

| File | Content |
|---|---|
| `session_<time>_<participant>.csv` | every gaze sample: time, condition, source (webcam/mouse), run, screen, x, y, confidence, valid, area, cue active, calibration quality/error |
| `<time>_<participant>_run<N>_heatmap.png` | heatmap of one run over a clean frame of the game |
| `<time>_<participant>_run<N>_summary.json` | samples, usable ratio, mean confidence, share of gaze per area, cues (shown / would have been shown in baseline), return latencies, outcomes, score, distance, adaptation log |
| `<time>_<participant>_<screen>_heatmap.png` | menu screens with ≥ 60 samples (written on exit) |
| `calibration_<time>_<profile>.json` | calibration + validation data and errors |

Heatmap = confidence-weighted samples (≥ 0.35) on a 480 × 270 grid, Gaussian with σ = max(40 px,
half the calibration error), normalised, colour-mapped. A new run starts a new heatmap; **F4**
resets it by hand. Mouse samples are labelled **SIMULATED** on the image and are excluded by the
offline tool unless `--allow-simulated` is given.

```bash
python gaze_heatmap.py "logs/gaze/session_*.csv" --context PLAYING --out heatmaps/
python gaze_heatmap.py "logs/gaze/session_*.csv" --context PLAYING --condition adaptive --merge --out adaptive_all.png
python gaze_heatmap.py "logs/gaze/session_*.csv" --context PLAYING --condition baseline --merge --out baseline_all.png
```

**Suggested protocol for Lydia (5 users):** each participant calibrates, plays one run with
`--gaze-adaptation off` and one with `on` (counterbalance the order), `--participant P01`..`P05`.
Compare per condition: area shares (road vs. HUD), cues and return latency, distance/score, and
the calibration error. With 5 users report descriptive statistics; any test result is
exploratory.

## 8. Testing and demonstration

```bash
python test_gaze.py        # 22 tests, no camera needed
python test_hub.py         # existing hub tests still pass
```

Live demo checklist:
1. `python run_ayatla.py --participant DEMO`, F11, body calibration, follow the 13 dots.
2. Show the result screen (quality, error) → open palm.
3. Play: look at the road → HUD fades; look at the score → it brightens and is highlighted;
   look at the HUD while an obstacle approaches in your lane → cue appears; look back → it goes.
4. F3 shows the live heatmap; die once → the run heatmap is in `logs/gaze/`.
5. The vision debug window shows the face box, the iris points, gaze confidence and reason, Face
   Mesh time in ms, and a mini screen with the current estimate (green) and calibration dot.
6. No camera? `python game.py --no-hub --mouse-gaze` shows the same screens with the mouse as a
   simulated gaze (label it as simulation).

## 9. Hub messages

| Direction | Message |
|---|---|
| vision → game | `{"type":"gaze","x":0.51,"y":0.63,"conf":0.74,"valid":true}` (15 Hz) |
| vision → game | `{"type":"gaze_calibration","phase":"settle|collect","kind":"calibrate|validate","index":2,"total":13,"target":[0.5,0.1],"progress":0.4,"face":true}` |
| vision → game | `{"type":"gaze_calibration","done":true,"ok":true,"quality":"fair","validation_error":0.11,"cv_error":..,"error_px":211,"adapt_ok":true}` |
| vision → game | `{"type":"gaze_status","available":true,"calibrated":true,"quality":"fair","adapt_ok":true,"validation_error":0.11,"proc_ms":6.2}` (every 2 s) |
| game → vision | `{"type":"gaze_command","action":"restart"}` |

## 10. Integration notes for Tiko (emotion-adaptive UI + final integration)

* **One Face Mesh:** `GazeTracker.face_landmarks` holds the latest Face Mesh result (478 points,
  crop-relative) and `GazeTracker.face_box` the crop. If the emotion model needs face landmarks,
  read them from there instead of starting a second Face Mesh. Note that Face Mesh only runs while
  gaze is calibrating or streaming; tell me if emotion needs it on other screens.
* **Route every emotion-driven UI change through the arbiter** in `game.py`:
  ```python
  self.adapt.request("emotion", "game_pace", 0.9, priority=2, hold=4.0)
  pace = self.adapt.get("game_pace", 1.0)
  ```
  Channels: gaze owns `hud_visibility`, `attention_cue`; emotion owns `game_pace`, `difficulty`,
  `theme`, `encouragement`; `banner` is shared by priority (SAFETY 3 > ADAPTIVE 2 > INFO 1).
  While the eyes-on-road cue is active, pace/difficulty/theme changes are deferred and applied
  afterwards; each channel changes at most once per 3-5 s. Requests from the wrong owner are
  rejected and logged in `self.adapt.log`.
* If you need another channel, add it to `CHANNEL_OWNERS` / `MIN_INTERVAL` in `adaptation.py`.
* Merge order: this branch only appends to `screens.json`, `common.CONTEXTS`, `hub.FORWARDED`;
  conflicts should be limited to those lists.

## 11. Tuning

All constants are at the top of `gaze.py` (calibration timing, confidence, filter, crop) and
`adaptation.py` (dwell times, opacity, hazard time, cool-down).

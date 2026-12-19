# AYATLA Phase IV integration log

Integrator: Tiko · Branch: `develop` · Base: GitHub `main` (commit `43cea2d`), the common starting point of all three contributions.

| Branch | Owner | Feature | Source |
| --- | --- | --- | --- |
| `feature/face-emotion` | Tiko | Face identification, expression-based adaptive interface | written in this repository |
| `feature/context-awareness` | Ahmed | Context-based CRUD (per-player Main Menu greeting), context awareness | `AYATLA_Phase3.patch` applied to `main` (applies cleanly; result byte-identical to Ahmed's full files) |
| `feature/unity-ar` | Lydia | Unity AR run companion (Vuforia, webcam Play Mode) + `run_state` feed | Lydia's `AYATLA_PartA_AR` package (files identical to `main` + her documented patch) |
| `feature/gaze-tracking` | Abdo | Webcam gaze tracking (Face Mesh + iris), heatmaps, gaze-adaptive HUD, adaptation arbiter | `0001-gaze-tracking-heatmap-adaptive-hud.patch` applied with `git am --ignore-whitespace` (`main` has stray CR line endings). Result identical to Abdo's full files, line endings aside |

| `feature/action-recognition` | Youssef Gamal | $1 unistroke action recognition for skeleton trajectories (in `vision.py`) and YOLO object trajectories (`action_recognizer.py` service), `action` hub message | files from his `Youssef's Part` folder (an extracted snapshot of `main` + his changes; diff vs `main` = exactly his documented changes in `vision.py`, `hub.py`, `common.py`, `run_ayatla.py` + new files). His notes and paper sections are kept in `docs/handoff/youssef/` |
| `feature/yolo-tracking` | Anas | YOLO26n object detection + ByteTrack tracking, `objects` hub message, YOLO power-up | Anas's `01_Code/source` files (diff vs `main` = exactly his documented changes); his notes and interface specs kept in `docs/handoff/anas/` |

`main` is unchanged. Each branch starts from `main`; `develop` = `main` + the six merges.
Ahmed's and Lydia's handoff notes are kept in `docs/handoff/` and `Unity_AR/README_AR_SETUP.md`; Abdo's is `RUN - The City AYATLA/GAZE_README.md`.

## Merge results

| Merge | Text conflicts | Resolution |
| --- | --- | --- |
| face-emotion → develop | none | fast merge |
| context-awareness → develop | none (auto-merged `game.py`, `context_manager.py`, `screens.json`) | reviewed by hand: `refresh_identity`, `on_enter`, settings code |
| unity-ar → develop | `hub.py` (`ROLES`, `FORWARDED`) | `ROLES` = vision, bluetooth, game, **ar** (Lydia's Unity client name; Tiko's placeholder `unity` removed). `FORWARDED` = union of both lists |
| yolo-tracking → develop | `.gitignore`, `hub.py` (`FORWARDED`), `vision.py` (docstring, imports, tracking reset, per-frame block) | Kept both sides. In the per-frame block Anas's YOLO power-up stays **inside** the gesture section (next to the HSV object detector) and the face step follows **after** it. YOLO runs on the clean BGR frame before anything is drawn |
| action-recognition → develop (19 Dec) | `hub.py` (`ROLES`, `FORWARDED`), `vision.py` (CLI flags, set-up, per-frame block, debug draw) | Kept both sides. `ROLES` = vision, bluetooth, game, ar, object_tracker, action_recognizer. `FORWARDED` adds `object_track`, `action`. The $1 skeleton step stays inside the gesture section after Anas's YOLO power-up and before the face step; the debug overlay draws Youssef's `Action:` line and then the face and gaze overlays |
| gaze-tracking → develop | 18 blocks in `common.py`, `hub.py`, `vision.py`, `game.py`, all "both sides added at the same place" | Kept both every time. `vision.py`: one `SharedState` with two command queues (`face_enroll`, `gaze_command`); gaze runs on the RGB frame right after Pose, face analysis later on the same untouched frame. The identical `--no-hub` help-bar fix from Tiko and Abdo was kept once |

### One adaptation arbiter (Abdo's)

After the gaze merge, `game.py` imported Abdo's `AdaptationArbiter` from `adaptation.py` and then defined Tiko's class with the same name, which would have silently replaced Abdo's. Abdo's arbiter already reserved channels for "emotion" and is stricter (owned channels, priorities, minimum intervals, safety deferral), so it is now the only one:

| Before (Tiko) | Now (Abdo's arbiter) |
| --- | --- |
| slot `pace`, action `assist` | source `emotion`, channel `game_pace` = `assist` / `normal` |
| slot `mood`, "In the zone" | source `emotion`, channel `encouragement` = `in_the_zone` |
| generic hub message `adaptation` | removed (unused; Abdo's channels are fixed and owned) |

Effect: while Abdo's eyes-on-road safety cue is shown, an assist change is **deferred** and applied when the cue ends, so the two adaptations never change the screen at the same moment. The deferral is logged in `logs/adaptation.csv` as `assist_on_deferred`.

## Integration changes (beyond the three branches)

| File | Change | Why |
| --- | --- | --- |
| `hub.py` | `quiet_log()`: `run_state`, `gaze`, `gaze_status`, `gaze_calibration` and repeated `face_status` / `expression` / enrolment-progress messages are forwarded but not written to `hub.log` (one rule replacing Abdo's `QUIET` and Tiko's list) | 10 Hz AR feed, 15 Hz gaze and 1 Hz repeats flooded the log. Lydia's README already said `run_state` is not logged, but her `hub.py` did not implement it |
| `hub.py` | `objects` added to the quiet log list | sent on every processed frame |
| `vision.py` | `--yolo-every N` (default 1 = Anas's behaviour) | lets the team run YOLO on every 2nd or 3rd frame if gestures get slow, without editing code |
| `Setup.bat`, `requirements.txt` | After `pip install`, remove `opencv-python` / `opencv-python-headless` and force-reinstall `opencv-contrib-python==4.11.0.86` + `numpy==1.26.4`. Non-fatal check that `ultralytics` imports | `ultralytics` pulls `opencv-python`, which shares the `cv2` folder with `opencv-contrib-python`. **Uninstalling it alone (Anas's manual fix) deletes shared files and breaks `import cv2`.** This was reproduced in the test environment, and the force-reinstall repairs it |
| `test_yolo_tracker.py` (new) | 8 tests with a stand-in YOLO model | torch and the weights cannot be downloaded in the integration workspace |
| `game.py` | `Game` reads Abdo's new options (`no_gaze`, `gaze_adaptation`, `participant`, `mouse_gaze`) with defaults | Ahmed's and Tiko's tests (and any older launcher) construct `Game` without them and crashed |
| `content/screens.json` | Greeting help: "Signed-in players (face or Bluetooth) can personalize…"; guest label "Sign in to use" | Ahmed's text said "Bluetooth" only; face-signed-in players use the same profile and can use the greeting |
| `test_face_module.py` | Role test now checks `ar` instead of `unity` | follows the `ROLES` resolution |
| `test_integration.py` (new) | 4 cross-feature tests (below) | proves the three features work together |
| `action_recognizer.py` | New `objects_to_object_track()`: the service also accepts vision's per-frame YOLO `objects` message, converts it to its batched `object_track` form (normalised centroid, track id, class, confidence, timestamp) and ignores the `person` class | Youssef's service only listened for `object_track` from a separate tracker process that does not exist; Anas's YOLO runs inside `vision.py` and sends `objects`. Converting at the receiver keeps one camera owner and one sender. The player's own body moves constantly and is handled by the skeleton recognizer, so `person` tracks would only produce false swipes |
| `hub.py` | `object_track` added to the quiet log list | per-frame stream if a separate tracker is ever used |
| `test_integration.py` | 2 more tests: `objects` → `object_track` conversion (person ignored), and a bottle swiped right-to-left in YOLO frames recognised as `obj_swipe_left` | proves Anas's output drives Youssef's recognizer |

No existing gesture mapping was changed. No new pip dependency was added by the integration.

### Compatibility checks done by reading the code

- Ahmed's greeting feature uses `ContextManager.is_bluetooth_user()` = "profile is not guest". With Tiko's change, `profile_id()` accepts `mode` `face` as well as `bluetooth`, so face-signed-in players get the greeting row. Tested.
- Ahmed's identity-change guard (`refresh_identity` → `begin_settings`) stays next to Tiko's face profile creation in the same function.
- Lydia's `emit_run_state()` sends only game data (lanes, objects, score). No face or expression data reaches the AR client. Tested.
- Tracking loss (Ahmed's context awareness) freezes the run and the assist easing. No adaptation changes happen outside `PLAYING`. Tested.

## Not integrated (open questions)

- **Lydia's `ar_udp_bridge.py` + top-level `hub.py` (newer copy, 18 Dec 14:54).** They forward YOLO `objects` messages to Unity on UDP port 5055. Nothing in her Unity scripts listens on UDP (they use TCP 5000, role `ar`), and no `objects` messages exist yet (Anas's YOLO is not integrated). Kept out until Lydia confirms what it is for and Anas's message format is known.
- **Camera sharing for AR.** Vuforia needs the webcam, and `vision.py` holds it. Lydia's documented demo runs the game in keyboard mode (`AR_Demo.bat`, no gestures). Gestures + AR together would need a second camera (not tested).
- **$1 actions do not change gameplay (by design).** Youssef's `action` messages are telemetry: the game ignores them, and the gameplay gestures (lanes, squat, jump) still come from the existing rules and $P. His handoff asks not to translate actions into a second gameplay gesture. Mapping e.g. `obj_circle_cw` to a power-up would be a one-line addition in `Game.handle_message()` if the team wants it.
- **Youssef's object templates are synthetic** (8 generated shapes) and his object results are from simulated tracks; no live YOLO-to-$1 run has been done yet.
- **Real YOLO not run in the integration workspace.** PyTorch's server and the weight downloads are blocked there, so the wrapper was tested with a stand-in model. The first live run on the laptop downloads `yolo26n.pt` (falls back to `yolo11n.pt` / `yolov8n.pt`), so it needs internet once.
- **Possible false YOLO power-up.** A non-person object in the top 42 % of the camera image for 0.5 s gives `object_power_up` (once per appearance). A bottle or vase on a shelf behind the player can trigger it at the start of a run. Check live.
- Lydia's `ar_udp_bridge.py` (not merged) forwards exactly this `objects` message to Unity. It becomes useful once her Unity side listens on UDP 5055.
- **CPU load.** Pose, Hands, gaze Face Mesh (every frame by default), YOLO26n (every frame by default) and the face module (about 5 Hz) now all run in `vision.py` on one laptop CPU. Before the gaze and YOLO merges the laptop's debug window showed about 14 FPS. A smoke run of the real vision loop on a photo, in the 2-core workspace (face models off, stand-in YOLO), gave about 30 FPS, which is not representative. If gestures get slow, try `--yolo-every 3` and `--gaze-every 2`, and read the FPS line in the debug window.

## Test results (cloud workspace and the laptop, 19 Dec 2026, after all six merges)

On the laptop (Windows 11, Python 3.12 venv): `Ran 100 tests ... OK (skipped=2)` — the 2 skips are Abdo's Face Mesh photo tests (scikit-image not installed).

Run with **the laptop's exact versions**: Python 3.12, mediapipe 0.10.21, opencv-contrib 4.11.0.86, numpy 1.26.4, pygame 2.6.1 (+ scikit-image for Abdo's two Face Mesh photo tests).

| Suite | Owner | Tests | Result |
| --- | --- | ---: | --- |
| `test_hub.py` | original | 5 | pass |
| `test_face_module.py` | Tiko | 28 | pass |
| `test_context_greeting.py` | Ahmed | 17 | pass |
| `test_ar_feed.py` | Lydia | 2 | pass |
| `test_gaze.py` | Abdo | 22 | pass |
| `test_yolo_tracker.py` | integration (Anas's module) | 8 | pass |
| `test_integration.py` | integration | 6 | pass |
| `test_dollar1.py` | Youssef | 12 | pass |
| **Total** | | **100** | **pass** |

**Vision smoke run:** the real `vision.py` main loop was run for 60 frames on a still photo with a fake camera, all modules on (stand-in YOLO). It sent `objects` on every frame, plus `gaze_status` and gestures, without errors.

After the gaze merge, a rendered PLAYING frame was checked with assist on: the assist label sits between the HUD panels, and the arbiter reports `game_pace = assist`.

`test_integration.py` covers:

1. Ahmed's greeting create / read / delete for a **face**-signed-in player, with two face players kept isolated.
2. The `run_state` feed while playing, with no face data in it.
3. Tracking loss freezing the run and assist mode, and recovery resuming the same run.
4. **End to end with real processes:** `hub.py` and `game.py` started as separate processes on a temporary copy of the game folder, with a stand-in vision client and a stand-in Unity `ar` client. The flow covered calibration → Main Menu → gestures → Player Mode → face recognised → OK → PLAYING as the face user, with `run_state` arriving at the AR client. The face player's profile was created, and the game process kept running.

Screenshots of the Settings screen were also checked after the merge, for a face player (greeting row active) and a guest (greeting row locked).

**Action recognition, end to end with real processes (19 Dec):** `hub.py` + `action_recognizer.py --mode hub` + a stand-in vision client sending 60 YOLO `objects` frames (a bottle swiped right to left, a moving person) + a stand-in game client. The game received `action` `obj_swipe_left` (score 0.999, `bottle`, track 7); the person produced nothing. A 120-frame smoke run of the real `vision.py` loop loaded the 35 $1 skeleton templates and ran without errors.

Run everything on the laptop:

```
.venv\Scripts\python -B -m unittest test_hub test_face_module test_context_greeting test_ar_feed test_gaze test_yolo_tracker test_integration test_dollar1
```

## Manual tests still to do (need hardware or people)

| Test | Who | Needs |
| --- | --- | --- |
| Full launch of `AYATLA.bat` from the integrated folder (camera, all processes) | Tiko | laptop |
| Ahmed's greeting CRUD by real gestures, with a face-signed-in player: create → Main Menu → update → restart app → delete | Tiko or Ahmed | laptop |
| Greeting CRUD with a real **Bluetooth** device + restart persistence + two players | Ahmed | a Bluetooth phone |
| Physical tracking loss and recovery during a run (step out of frame ~2 s, step back) | anyone | laptop |
| Unrecognised person is not signed in as an enrolled player | Tiko + one more person | a second person |
| Unity AR Tier 1 (marker shows the simulated city) and Tier 2 (`AR_Demo.bat` live mirror) | Lydia | Unity + Vuforia key + printed marker |
| Unity scripts compile in the real Unity Editor | Lydia | Unity |
| Gaze calibration (13 dots, F11 first) → glanceable HUD → eyes-on-road cue → F3 heatmap; check `logs/gaze/` | Abdo or Tiko | laptop |
| YOLO live: person box with stable ID, bottle/phone/cup labelled, trajectory line follows the object; `--no-yolo` still works; no false power-up from objects in the background | Anas or Tiko | laptop + internet once (weights) |
| Everything on together: vision FPS with gaze + face + gestures (try `--gaze-every 2` if below ~12 FPS) | Tiko | laptop |
| Assist deferred while the eyes-on-road cue shows (frown while looking away from the road with an obstacle ahead) | Tiko + Abdo | laptop |
| $1 actions live: lean each way, squat, raise both wrists (vision window `Action:` line); swipe/circle a bottle or phone and read `[action]` lines in the console; check no actions while standing still | Youssef or Tiko | laptop |

# Face identification and expression-based adaptation (Phase IV)

Owner: Tiko · Branch: `feature/face-emotion`

Covers two Phase IV items:

- *Capture user ID using face identification*
- *Facial expression monitoring and adaptive interface based on the current emotion*

AYATLA estimates the player's **visible facial expression**. It does not measure what the player feels, and the UI and paper avoid saying so.

## What it does

| Feature | How | Where |
| --- | --- | --- |
| Face detection | OpenCV YuNet (`face_detection_yunet_2023mar.onnx`), score ≥ 0.9, largest face only, ≥ 40 px wide | `face_module.py` |
| Face identification | OpenCV SFace 128-D embedding, cosine similarity against enrolled templates. Log-in needs score ≥ 0.40, a 0.05 lead over the next user, and 4 of the last 6 frames agreeing. Below 0.363 (OpenCV's published SFace threshold) for 3 s means **unknown** | `face_module.py` (`IdentityDecider`) |
| Mapping to profiles | A recognised face sets hub `mode: "face"` + `user: <id>`. `ContextManager` loads the same `content/profiles/<id>.json` that Bluetooth uses | `context_manager.py`, `game.py` |
| Unknown / fallback | Player Mode → "Sign in with your face". With no match in 4 s, Bluetooth sync starts. Guest is always available. Without model files, face sign-in reports `disabled` and Bluetooth runs directly | `game.py` |
| Enrolment | Player Mode → **4 fingers** → consent screen → **OK sign** → 15 good samples (one face, ≥ 80 px, sharp). The face attaches to the signed-in player, or a new `user_NN` profile is created | `FACE_ENROLL` in `screens.json`, `game.py` |
| Expression estimate | Two signals at about 5 Hz, only while PLAYING. **FER+** (8 classes, aligned face crop) gives the *positive* score (smiles). **MediaPipe FaceLandmarker blendshapes** give the *strained* evidence: tension = max of brow-down, mouth-frown and lips-pressed (left/right mean). It is compared with the player's own resting level (10th percentile of the last ~60 s; margin 0.10, full at +0.40). Fused into positive / neutral / strained | `face_module.py` (`fuse_groups`, `TensionBaseline`) |
| Why two signals | Live test (18 Dec): FER+ read a deliberate frown as *neutral* 0.86–0.92 (strained 0.15). Blendshape tension rose from a resting 0.07 to 0.45, giving strained 0.90. FER+ detected smiles well (happiness 0.60–0.85) | `expression_check.py` shows both live |
| Stability | FER+ frames with top-class probability < 0.55 are ignored. EMA α = 0.2. Strained turns on after > 0.6 for 4 s and off after < 0.4 for 6 s. A missing face holds 2 s, then decays to neutral | `ExpressionSmoother` |
| Adaptation | Sustained *strained* → **Assist mode**: speed eased to 85 % and obstacle gaps ×1.2 over 2 s, cool blue tint, HUD chip "Assist on: easing the pace". At most one switch per 10 s. *Positive* → "In the zone" label only. Score multiplier never changes. Requests go through Abdo's shared `AdaptationArbiter` (`adaptation.py`) as source `emotion` on channels `game_pace` and `encouragement`; while his eyes-on-road safety cue is shown, a pace change is deferred until it ends | `game.py` (`update_adaptation`, `Run`), `adaptation.py` |
| Logging | Each adaptation change → `logs/adaptation.csv` (time, profile, state, smoothed scores) for the experiments | `game.py` |

## Privacy and consent

- The consent screen explains what is stored before any capture. Nothing is captured until the OK sign.
- Only 128-number templates are stored, in `face_db/embeddings.json`. **No images or video are saved.** `face_db/` is in `.gitignore`, so it never reaches GitHub.
- To list templates: `python face_module.py --list`. To delete one: `python face_module.py --forget user_01`.
- Expression estimates are not stored. Only adaptation events (state + scores) are logged.
- Expression adaptation can be turned off with `game.py --no-adapt`, `vision.py --no-expression`, or `"expression_adaptation": false` in a profile.

## Install (once per laptop)

1. Run `Setup.bat`. It now runs `download_models.py` after installing the libraries.
2. Or by hand: `.venv\Scripts\python download_models.py`. It needs about 75 MB, and the files go in `models\`.
3. If a download is blocked, open the page printed by the script, save the `.onnx` file into `models\`, then run `python download_models.py --check`.
4. No new pip packages are needed: OpenCV 4.11 includes YuNet, SFace and the DNN module, and MediaPipe (already used for body tracking) runs the blendshape model `face_landmarker.task`.
5. Compare `models\MODELS.sha256` between team laptops so everyone runs the same files.

## Test

Automated, with no camera or models needed:

```
.venv\Scripts\python test_face_module.py   # 24 tests: decisions, smoothing, enrolment, stub pipeline, hub, profiles
.venv\Scripts\python test_hub.py           # existing hub tests still pass
```

Keyboard test without camera or hub:

```
.venv\Scripts\python game.py --no-hub
```

C skips calibration. Then go to Player Mode:

- **F**: fake a recognised face (user_01), then **O** (OK) to sign in.
- **4**: open face registration, then **O** to agree.
- In a run, **M** cycles the fake expression (neutral → strained → positive). Strained turns on Assist mode.

Live, on the demo laptop (`AYATLA.bat`):

1. The vision debug window shows `Face: ...` and `Expression (estimate): ...` lines and a box around the face.
2. Unenrolled person → Player Mode card says "Face not recognised" within about 3 s.
3. Register (4 fingers → OK). The ring fills to 100 % and the run starts as that player.
4. Back in Player Mode → "Recognised: NAME · match 0.xx" → OK → the run starts with that profile's colours and best score.
5. A second, unenrolled person → never logged in as the first person.
6. During a run, hold a frown or tense face for about 5 s → Assist chip, blue tint, slower pace. Relax for about 7 s → back to normal (at least 10 s after it switched on).
7. Delete the models folder → the game still runs and sign-in falls back to Bluetooth.

Record the match scores you see in steps 4–5. They are real numbers you can quote in the paper.

Live check without the game: `.venv\Scripts\python expression_check.py` (close the game first). It shows the FER+ classes, tension, resting level, fused scores and the state.

## Live results so far (Tiko's laptop, 18 Dec 2026, one person, indoor light)

| Check | Result |
| --- | --- |
| Models load (`download_models.py --check`) | All OK |
| Automated tests | 28 / 28 pass |
| Enrolment | 15 samples in about 16 s → `user_02` |
| Face sign-in, enrolled user | Recognised, cosine match **0.86** (threshold 0.40) |
| Unenrolled person | **Not yet tested** (a second person is needed) |
| Smile (FER+) | happiness 0.60–0.85 |
| Frown, FER+ only | neutral 0.86–0.92, strained ≤ 0.15 (not detected) |
| Frown, blendshape tension | 0.45 vs resting 0.07 → strained 0.90 → STRAINED |
| Assist mode in a real run | Triggered ("Assist on: easing the pace") |

These are single-user functional checks, not an accuracy evaluation.

## Integration changes (for the integration log)

| File | Change |
| --- | --- |
| `face_module.py` (new) | Detection, identification, enrolment, expression estimate, smoothing, privacy CLI |
| `download_models.py` (new) | Model download (incl. `face_landmarker.task`) + SHA-256 + load check |
| `expression_check.py` (new) | Live diagnostic of the expression signals (no game) |
| `test_face_module.py` (new) | 28 tests |
| `vision.py` | Imports `FaceAnalyzer`; runs it on the same frames (no second camera); relays `face_enroll` commands; `--no-face`, `--no-expression` |
| `hub.py` | `FORWARDED` += `face_status`, `face_enroll`, `expression`; `mode` accepts `face` |
| `common.py` | `FACE_ENROLL` context; `IDENTIFIED_MODES`, `MODES` |
| `context_manager.py` | `face` loads the profile exactly like `bluetooth` |
| `game.py` | Face sign-in + fallback, `FACE_ENROLL` screen, expression adaptation through Abdo's arbiter (channels `game_pace`, `encouragement`), assist mode in `Run`, HUD chips, CSV log, no-hub keys F and M, `--no-adapt`. **Bug fix:** the `--no-hub` key-help bar passed `rrect` arguments in the wrong order and crashed on the first frame |
| `content/screens.json` | Player Mode left card is now "Sign in with your face"; 4 fingers → `FACE_ENROLL`; new `FACE_ENROLL` screen |
| `content/guest.json` | `expression_adaptation: true` default |
| `Setup.bat`, `requirements.txt` | Model download step; note that no new package is needed |
| `.gitignore` (new) | `face_db/`, `models/*.onnx`, `.venv/` |

## Message formats

```
vision -> game  {"type":"face_status","status":"recognized|unknown|searching|no_face|disabled",
                 "user":"user_01","name":"Anas","score":0.61,"repeat":false}
game -> vision  {"type":"face_enroll","action":"start|cancel","user":"user_03","name":"Player 3"}
vision -> game  {"type":"face_enroll","action":"progress|done|error","user":"user_03","progress":0.4,"message":"..."}
vision -> game  {"type":"expression","state":"neutral|positive|strained",
                 "smoothed":{"positive":0.1,"neutral":0.3,"strained":0.6},"confidence":0.72,"repeat":false}
```

## Known limits (report honestly)

- Thresholds come from OpenCV's published SFace value plus a stricter margin. They have **not** been tuned on our own data. No accuracy figure exists unless we measure one.
- FER+ was trained on internet face images. On our webcam it missed deliberate frowns entirely, so it is used only for smiles. Blendshape tension depends on lighting and head angle, and its margin (0.10 / 0.40) was set from one person's live test.
- Facial expressions do not reliably reveal internal emotional states. The adaptation reacts to a sustained visible expression only.
- Code was tested headless with stub models and keyboard fakes. The real models still need the live checklist above on the demo laptop.

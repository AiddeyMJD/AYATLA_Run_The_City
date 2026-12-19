"""
face_module.py - face identification and facial-expression estimation for AYATLA.

Runs INSIDE vision.py on the frames vision already reads, so the webcam is
opened by one process only. Uses only OpenCV (already in requirements.txt):

    YuNet  (cv2.FaceDetectorYN)   face detection + 5 landmarks
    SFace  (cv2.FaceRecognizerSF) 128-D face embedding, cosine matching
    FER+   (cv2.dnn, ONNX)        8-class facial-expression probabilities
    MediaPipe FaceLandmarker      52 face blendshapes (brow down, mouth frown,
                                  lips pressed, ...) - measures the frown that
                                  FER+ often reads as "neutral" on webcams

Model files go in models/ (run `python download_models.py` once). If a model
is missing, the matching feature switches itself off and the game runs as
before.

Privacy: only 128-number face templates are stored (face_db/embeddings.json,
kept out of git). No face images are written anywhere. Remove a person with:
    python face_module.py --forget user_01
    python face_module.py --list

Wording: the FER+ output is an estimate of the VISIBLE facial expression. It
is not a measurement of what the player feels, and nothing in AYATLA claims
otherwise.

Messages produced (sent to the hub by vision.py):
    {"type":"face_status","status":"disabled|no_face|searching|recognized|unknown",
     "user":"user_01"|null,"name":"Anas"|null,"score":0.62,"repeat":false}
    {"type":"face_enroll","action":"progress|done|error","user":..,"progress":0.4,
     "message":".."}
    {"type":"expression","state":"neutral|positive|strained","smoothed":{...},
     "confidence":0.71,"repeat":false}
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import cv2
except ImportError:          # the pure logic below is still importable for tests
    cv2 = None

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
FACE_DB_PATH = BASE_DIR / "face_db" / "embeddings.json"

YUNET_FILE = "face_detection_yunet_2023mar.onnx"
SFACE_FILE = "face_recognition_sface_2021dec.onnx"
FERPLUS_FILE = "emotion-ferplus-8.onnx"
BLENDSHAPE_FILE = "face_landmarker.task"

# ---------------------------------------------------------------------------
# Tunable constants (all in one place; the paper quotes these values)
# ---------------------------------------------------------------------------
ANALYSIS_INTERVAL = 0.2      # s between face analyses (~5 Hz); gestures keep full FPS
DETECT_SCALE = 0.75          # YuNet runs on a 0.75x copy of the frame (speed)
DETECT_SCORE = 0.9           # YuNet minimum face score (OpenCV Zoo default)
MIN_FACE_PX = 40             # ignore faces narrower than this (original pixels)
ENROLL_MIN_FACE_PX = 80      # enrolment needs a closer, larger face
ENROLL_MIN_SHARPNESS = 30.0  # variance of Laplacian of the aligned crop
ENROLL_SAMPLES = 15          # embeddings collected per enrolment
ENROLL_MIN_GAP = 0.25        # s between accepted enrolment samples (pose variety)
ENROLL_TIMEOUT = 25.0        # s before an enrolment gives up

# SFace: OpenCV publishes 0.363 as the same-identity cosine threshold.
MATCH_THRESHOLD = 0.363      # below this for every user = not an enrolled face
ACCEPT_THRESHOLD = 0.40      # stricter score needed to log someone in
ACCEPT_MARGIN = 0.05         # best user must beat the runner-up user by this
VOTE_WINDOW = 6              # last N analysed frames ...
VOTE_NEEDED = 4              # ... of which N must agree (~1.2 s at 5 Hz)
UNKNOWN_AFTER = 3.0          # s of a visible, unmatched face -> "unknown"
FACE_GONE_AFTER = 2.0        # s without a face -> back to "no_face"
STATUS_REPEAT = 1.0          # s between repeated face_status messages

# FER+ (Barsoum et al., 2016) class order of the ONNX model output.
FER_CLASSES = ("neutral", "happiness", "surprise", "sadness",
               "anger", "disgust", "fear", "contempt")
EXPRESSION_GROUPS = {        # 8 fine classes -> 3 coarse states used by the UI
    "positive": ("happiness",),
    "neutral": ("neutral", "surprise"),
    "strained": ("sadness", "anger", "disgust", "fear", "contempt"),
}
GROUP_ORDER = ("positive", "neutral", "strained")
CONFIDENCE_GATE = 0.55       # top FER+ class probability needed to use a frame
# Blendshape "tension" = strongest of brow-down / mouth-frown / lips-pressed
# (each the mean of the left and right coefficient, 0..1). It is compared with
# the player's OWN resting level (a low percentile of the recent values), so a
# person whose brows sit low at rest is not read as frowning.
TENSION_SHAPES = (("browDownLeft", "browDownRight"),
                  ("mouthFrownLeft", "mouthFrownRight"),
                  ("mouthPressLeft", "mouthPressRight"))
TENSION_MARGIN = 0.10        # rise above the resting level that still counts as nothing
TENSION_RANGE = 0.30         # rise (after the margin) that counts as fully strained
BASELINE_WINDOW = 300        # analysed frames kept for the resting level (~60 s at 5 Hz)
BASELINE_PERCENTILE = 10     # resting level = 10th percentile of that window
BASELINE_MIN_SAMPLES = 10    # until then a fixed resting level is assumed
BASELINE_DEFAULT = 0.10
EMA_ALPHA = 0.2              # exponential moving average weight (~1 s at 5 Hz)
STRAINED_ON, STRAINED_ON_SECONDS = 0.6, 4.0
STRAINED_OFF, STRAINED_OFF_SECONDS = 0.4, 6.0
POSITIVE_ON, POSITIVE_ON_SECONDS = 0.6, 2.0
POSITIVE_OFF, POSITIVE_OFF_SECONDS = 0.4, 3.0
EXPRESSION_HOLD = 2.0        # s the last estimate is held when the face is missing
EXPRESSION_REPEAT = 1.0      # s between repeated expression messages

# Contexts (hub screens) in which each feature runs: saves CPU elsewhere.
IDENTIFY_CONTEXTS = frozenset({"MAIN_MENU", "PLAYER_MODE", "FACE_ENROLL"})
EXPRESSION_CONTEXTS = frozenset({"PLAYING"})


# ===========================================================================
# Pure logic (no models needed; unit-tested in test_face_module.py)
# ===========================================================================
def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def softmax(x: Sequence[float]) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).ravel()
    e = np.exp(x - np.max(x))
    return e / e.sum()


def group_probabilities(probs: Sequence[float]) -> Dict[str, float]:
    """8 FER+ probabilities -> {"positive","neutral","strained"} (sums to 1)."""
    p = dict(zip(FER_CLASSES, (float(v) for v in probs)))
    return {g: sum(p[c] for c in classes) for g, classes in EXPRESSION_GROUPS.items()}


class FaceDB:
    """Enrolled face templates: user id -> list of 128-D unit vectors.

    Stored as JSON with atomic writes. Holds templates only, never images.
    """

    VERSION = 1

    def __init__(self, path: Path = FACE_DB_PATH):
        self.path = Path(path)
        self.users: Dict[str, dict] = {}
        self.load()

    def load(self) -> None:
        self.users = {}
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                doc = json.load(f)
        except (OSError, ValueError):
            return
        for uid, entry in (doc.get("users") or {}).items():
            vecs = [np.asarray(v, dtype=np.float32) for v in entry.get("vectors", [])]
            vecs = [v / max(np.linalg.norm(v), 1e-9) for v in vecs if v.shape == (128,)]
            if vecs and entry.get("consent", False):
                self.users[uid] = {**entry, "vectors": vecs}

    def save(self) -> bool:
        doc = {"version": self.VERSION, "model": SFACE_FILE,
               "note": "Face templates only (no images). Delete with face_module.py --forget ID.",
               "users": {uid: {**e, "vectors": [[round(float(x), 6) for x in v] for v in e["vectors"]]}
                         for uid, e in self.users.items()}}
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=str(self.path.parent), suffix=".tmp")
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(doc, f)
            os.replace(tmp, self.path)
            return True
        except OSError:
            return False

    def enroll(self, uid: str, name: str, vectors: List[np.ndarray]) -> bool:
        vecs = [np.asarray(v, dtype=np.float32).ravel() for v in vectors]
        vecs = [v / max(np.linalg.norm(v), 1e-9) for v in vecs]
        self.users[uid] = {"name": name or uid, "consent": True,
                           "enrolled": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                           "vectors": vecs}
        return self.save()

    def forget(self, uid: str) -> bool:
        if uid not in self.users:
            return False
        del self.users[uid]
        return self.save()

    def name(self, uid: Optional[str]) -> Optional[str]:
        return self.users.get(uid, {}).get("name") if uid else None

    def best_scores(self, embedding: np.ndarray) -> List[Tuple[str, float]]:
        """Best cosine similarity per enrolled user, highest first."""
        e = np.asarray(embedding, dtype=np.float32).ravel()
        e = e / max(np.linalg.norm(e), 1e-9)
        out = []
        for uid, entry in self.users.items():
            sims = np.stack(entry["vectors"]) @ e
            out.append((uid, float(np.max(sims))))
        out.sort(key=lambda t: -t[1])
        return out


class IdentityDecider:
    """Turns per-frame match scores into a stable identity decision.

    accept  : best >= ACCEPT_THRESHOLD, beats runner-up by ACCEPT_MARGIN, and
              the same user wins VOTE_NEEDED of the last VOTE_WINDOW frames
    unknown : a face is visible but no user reaches MATCH_THRESHOLD for
              UNKNOWN_AFTER seconds
    between the two thresholds the decider keeps waiting ("searching") - an
    uncertain face never logs anyone in.
    """

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.votes: deque = deque(maxlen=VOTE_WINDOW)
        self.status = "no_face"
        self.user: Optional[str] = None
        self.score = 0.0
        self.unmatched_since: Optional[float] = None
        self.last_face = -1e9

    def update(self, scores: Optional[List[Tuple[str, float]]], now: float) -> Tuple[str, Optional[str], float]:
        """scores=None: no face in this frame. []: a face, but nobody enrolled."""
        if scores is None:
            if now - self.last_face > FACE_GONE_AFTER:
                if self.status != "no_face":
                    self.reset()
            return self.status, self.user, self.score
        self.last_face = now
        best_uid, best = scores[0] if scores else (None, 0.0)
        runner = scores[1][1] if len(scores) > 1 else -1.0
        self.score = best
        candidate = best_uid if (best >= ACCEPT_THRESHOLD and best - runner >= ACCEPT_MARGIN) else None
        self.votes.append(candidate)

        if best >= MATCH_THRESHOLD:
            self.unmatched_since = None
        elif self.unmatched_since is None:
            self.unmatched_since = now

        if candidate and sum(1 for v in self.votes if v == candidate) >= VOTE_NEEDED:
            self.status, self.user = "recognized", candidate
        elif self.status == "recognized" and self.user and best_uid == self.user and best >= MATCH_THRESHOLD:
            pass                                    # keep a recognized user while they still match
        elif self.unmatched_since is not None and now - self.unmatched_since >= UNKNOWN_AFTER:
            self.status, self.user = "unknown", None
        else:
            self.status, self.user = "searching", None
        return self.status, self.user, self.score


class TensionBaseline:
    """Per-player resting level of blendshape tension -> strained evidence 0..1."""

    def __init__(self):
        self.values: deque = deque(maxlen=BASELINE_WINDOW)

    def reset(self) -> None:
        self.values.clear()

    @property
    def level(self) -> float:
        if len(self.values) < BASELINE_MIN_SAMPLES:
            return BASELINE_DEFAULT
        return float(np.percentile(np.asarray(self.values), BASELINE_PERCENTILE))

    def evidence(self, tension: float) -> float:
        """Add one tension value and return how strained it is (0..1)."""
        self.values.append(float(tension))
        rise = tension - self.level - TENSION_MARGIN
        return float(min(1.0, max(0.0, rise / TENSION_RANGE)))


def tension_from_blendshapes(shapes: Dict[str, float]) -> float:
    return max((shapes.get(a, 0.0) + shapes.get(b, 0.0)) / 2.0 for a, b in TENSION_SHAPES)


def fuse_groups(fer_probs: Optional[Sequence[float]], strained_evidence: Optional[float]) -> Optional[Dict[str, float]]:
    """Combine FER+ (good at smiles) with blendshape evidence (good at frowns).

    FER+ counts only when confident (CONFIDENCE_GATE). Returns None when
    neither source has a usable value for this frame (frame is ignored).
    """
    g = None
    if fer_probs is not None and float(np.max(fer_probs)) >= CONFIDENCE_GATE:
        g = group_probabilities(fer_probs)
    if strained_evidence is None:
        return g
    positive = g["positive"] if g else 0.0
    strained = max(strained_evidence, g["strained"] if g else 0.0)
    if positive + strained > 1.0:                       # keep it a distribution
        positive = positive / (positive + strained)
        strained = 1.0 - positive
    return {"positive": positive, "neutral": 1.0 - positive - strained, "strained": strained}


class ExpressionSmoother:
    """Confidence gate + EMA + dwell/hysteresis -> a stable coarse state."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.ema = {"positive": 0.0, "neutral": 1.0, "strained": 0.0}
        self.state = "neutral"
        self.confidence = 0.0
        self.last_seen = -1e9
        self.cond_since: Dict[str, Optional[float]] = {}

    def _held(self, key: str, cond: bool, now: float, seconds: float) -> bool:
        if not cond:
            self.cond_since[key] = None
            return False
        if self.cond_since.get(key) is None:
            self.cond_since[key] = now
        return now - self.cond_since[key] >= seconds

    def update(self, probs: Optional[Sequence[float]], now: float) -> str:
        """probs: 8 FER+ probabilities, or None when no face was analysed."""
        if probs is None:
            return self.update_groups(None, now, face_seen=False)
        probs = np.asarray(probs, dtype=np.float64)
        self.confidence = float(np.max(probs))
        g = group_probabilities(probs) if self.confidence >= CONFIDENCE_GATE else None
        return self.update_groups(g, now, face_seen=True)

    def update_groups(self, g: Optional[Dict[str, float]], now: float, face_seen: bool = True) -> str:
        """g: grouped scores for this frame (None = nothing usable this frame)."""
        if face_seen:
            self.last_seen = now
            if g is not None:                                # uncertain frames are ignored
                for k in self.ema:
                    self.ema[k] = (1 - EMA_ALPHA) * self.ema[k] + EMA_ALPHA * g[k]
        elif now - self.last_seen > EXPRESSION_HOLD:
            # Face missing for a while: decay towards neutral, never jump.
            for k in self.ema:
                target = 1.0 if k == "neutral" else 0.0
                self.ema[k] = (1 - EMA_ALPHA) * self.ema[k] + EMA_ALPHA * target
            self.confidence = 0.0

        s, p = self.ema["strained"], self.ema["positive"]
        if self.state == "strained":
            if self._held("strained_off", s < STRAINED_OFF, now, STRAINED_OFF_SECONDS):
                self.state = "neutral"
        elif self._held("strained_on", s > STRAINED_ON, now, STRAINED_ON_SECONDS):
            self.state = "strained"
        elif self.state == "positive":
            if self._held("positive_off", p < POSITIVE_OFF, now, POSITIVE_OFF_SECONDS):
                self.state = "neutral"
        elif self._held("positive_on", p > POSITIVE_ON, now, POSITIVE_ON_SECONDS):
            self.state = "positive"
        # timers of conditions not checked this frame must not carry over
        if self.state != "strained":
            self.cond_since["strained_off"] = None
        if self.state != "positive":
            self.cond_since["positive_off"] = None
        return self.state


class EnrollmentSession:
    """Collects ENROLL_SAMPLES good embeddings for one user (after consent)."""

    def __init__(self, uid: str, name: str, now: float):
        self.uid, self.name = uid, name
        self.started = now
        self.vectors: List[np.ndarray] = []
        self.last_sample = -1e9
        self.message = "Look at the camera"

    @property
    def progress(self) -> float:
        return min(1.0, len(self.vectors) / ENROLL_SAMPLES)

    def offer(self, embedding: Optional[np.ndarray], face_px: float, sharpness: float,
              n_faces: int, now: float) -> bool:
        """Offer one analysed frame. Returns True if the sample was kept."""
        if n_faces == 0 or embedding is None:
            self.message = "No face found - look at the camera"
        elif n_faces > 1:
            self.message = "Only one person in front of the camera, please"
        elif face_px < ENROLL_MIN_FACE_PX:
            self.message = "Come a little closer to the camera"
        elif sharpness < ENROLL_MIN_SHARPNESS:
            self.message = "Hold still for a moment"
        elif now - self.last_sample < ENROLL_MIN_GAP:
            return False
        else:
            self.vectors.append(np.asarray(embedding, dtype=np.float32).ravel())
            self.last_sample = now
            self.message = "Slowly turn your head a little left and right"
            return True
        return False

    def done(self) -> bool:
        return len(self.vectors) >= ENROLL_SAMPLES

    def timed_out(self, now: float) -> bool:
        return now - self.started > ENROLL_TIMEOUT


# ===========================================================================
# Model wrapper (needs OpenCV + the ONNX files)
# ===========================================================================
class FaceAnalyzer:
    """One object used by vision.py: call process() once per camera frame."""

    def __init__(self, model_dir: Path = MODEL_DIR, db_path: Path = FACE_DB_PATH,
                 enable_identity: bool = True, enable_expression: bool = True):
        self.db = FaceDB(db_path)
        self.decider = IdentityDecider()
        self.smoother = ExpressionSmoother()
        self.enrollment: Optional[EnrollmentSession] = None
        self.detector = self.recognizer = self.fer = None
        self.problems: List[str] = []
        self.last_analysis = -1e9
        self.last_face: Optional[np.ndarray] = None       # face row in frame pixels (for drawing)
        self.last_status_msg: Optional[tuple] = None
        self.last_status_sent = -1e9
        self.last_expr_state: Optional[str] = None
        self.last_expr_sent = -1e9
        self.det_size: Optional[Tuple[int, int]] = None
        self.landmarker = None
        self.baseline = TensionBaseline()
        self.last_tension: Optional[float] = None
        self.last_evidence: Optional[float] = None
        self.last_fer: Optional[np.ndarray] = None
        if cv2 is None:
            self.problems.append("OpenCV is not installed")
            return
        md = Path(model_dir)
        if enable_identity or enable_expression:
            self.detector = self._load(md / YUNET_FILE, lambda p: cv2.FaceDetectorYN.create(
                str(p), "", (320, 320), DETECT_SCORE, 0.3, 5000))
        if self.detector is not None and enable_identity:
            self.recognizer = self._load(md / SFACE_FILE, lambda p: cv2.FaceRecognizerSF.create(str(p), ""))
        if self.detector is not None and enable_expression:
            self.fer = self._load(md / FERPLUS_FILE, lambda p: cv2.dnn.readNetFromONNX(str(p)))
            self.landmarker = self._load(md / BLENDSHAPE_FILE, self._make_landmarker)
        # FER+ needs the aligned crop, which SFace makes; without SFace use a box crop.

    @staticmethod
    def _make_landmarker(path: Path):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision
        opts = mp_vision.FaceLandmarkerOptions(
            # buffer, not path: MediaPipe on Windows can fail on paths with spaces
            base_options=mp_python.BaseOptions(model_asset_buffer=Path(path).read_bytes()),
            running_mode=mp_vision.RunningMode.IMAGE, num_faces=1,
            output_face_blendshapes=True, min_face_detection_confidence=0.3)
        lm = mp_vision.FaceLandmarker.create_from_options(opts)
        lm._ayatla_mp = mp
        return lm

    def _blendshapes(self, frame, face) -> Optional[Dict[str, float]]:
        """Blendshapes of the face inside a square crop around the YuNet box."""
        x, y, w, h = (float(v) for v in face[:4])
        side = 1.8 * max(w, h)
        cx, cy = x + w / 2, y + h / 2
        H, W = frame.shape[:2]
        x0, y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
        x1, y1 = int(min(W, cx + side / 2)), int(min(H, cy + side / 2))
        if x1 - x0 < 20 or y1 - y0 < 20:
            return None
        crop = cv2.resize(frame[y0:y1, x0:x1], (256, 256))
        mp = self.landmarker._ayatla_mp
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).copy())
        res = self.landmarker.detect(img)
        if not res.face_blendshapes:
            return None
        return {c.category_name: float(c.score) for c in res.face_blendshapes[0]}

    def _load(self, path: Path, make):
        if not path.exists():
            self.problems.append(f"missing model {path.name} (run: python download_models.py)")
            return None
        try:
            return make(path)
        except Exception as exc:     # cv2.error and friends
            self.problems.append(f"cannot load {path.name}: {exc}")
            return None

    @property
    def identity_enabled(self) -> bool:
        return self.detector is not None and self.recognizer is not None

    @property
    def expression_enabled(self) -> bool:
        return self.detector is not None and (self.fer is not None or self.landmarker is not None)

    # ---------------------------------------------------------------- enrol
    def start_enrollment(self, uid: str, name: str, now: float) -> List[dict]:
        if not self.identity_enabled:
            return [{"type": "face_enroll", "action": "error", "user": uid,
                     "message": "Face models are not installed on this computer"}]
        self.enrollment = EnrollmentSession(uid, name, now)
        return [{"type": "face_enroll", "action": "progress", "user": uid, "progress": 0.0,
                 "message": self.enrollment.message}]

    def cancel_enrollment(self) -> None:
        self.enrollment = None

    # -------------------------------------------------------------- per frame
    def _detect(self, frame) -> np.ndarray:
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (int(w * DETECT_SCALE), int(h * DETECT_SCALE)))
        size = (small.shape[1], small.shape[0])
        if size != self.det_size:
            self.detector.setInputSize(size)
            self.det_size = size
        _, faces = self.detector.detect(small)
        if faces is None or len(faces) == 0:
            return np.zeros((0, 15), dtype=np.float32)
        faces = faces.astype(np.float32).copy()
        faces[:, :14] /= DETECT_SCALE                  # back to full-frame pixels
        faces = faces[faces[:, 2] >= MIN_FACE_PX]
        return faces[np.argsort(-(faces[:, 2] * faces[:, 3]))]   # largest first

    def _expression(self, crop_bgr) -> Optional[np.ndarray]:
        if self.fer is None:
            return None
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        blob = cv2.dnn.blobFromImage(gray, 1.0, (64, 64))   # FER+ takes raw 0-255 grey, 1x1x64x64
        self.fer.setInput(blob)
        return softmax(self.fer.forward())

    def _box_crop(self, frame, face):
        x, y, w, h = (int(round(v)) for v in face[:4])
        H, W = frame.shape[:2]
        x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
        return frame[y0:y1, x0:x1] if x1 > x0 and y1 > y0 else None

    def process(self, frame, now: float, context: str) -> List[dict]:
        """Analyse (at most every ANALYSIS_INTERVAL) and return hub messages."""
        want_id = self.identity_enabled and (context in IDENTIFY_CONTEXTS or self.enrollment is not None)
        want_expr = self.expression_enabled and context in EXPRESSION_CONTEXTS
        msgs: List[dict] = []
        if context in ("MAIN_MENU", "PLAYER_MODE", "CALIBRATION"):
            self.baseline.reset()              # a new player may start: relearn the resting level
        if not (want_id or want_expr):
            self.last_face = None
            if context not in IDENTIFY_CONTEXTS:
                self.decider.reset()
            if context not in EXPRESSION_CONTEXTS:
                self.smoother.reset()
                self.last_expr_state = None
            return msgs
        if now - self.last_analysis < ANALYSIS_INTERVAL:
            return msgs
        self.last_analysis = now

        faces = self._detect(frame)
        face = faces[0] if len(faces) else None
        self.last_face = face
        aligned = embedding = None
        if face is not None and self.recognizer is not None:
            aligned = self.recognizer.alignCrop(frame, face)
            if want_id:
                embedding = self.recognizer.feature(aligned).ravel()

        if want_id:
            if self.enrollment is not None:
                msgs += self._enroll_step(embedding, face, aligned, len(faces), now)
            scores = None if face is None else self.db.best_scores(embedding)
            status, user, score = self.decider.update(scores, now)
            msgs += self._status_msg(status, user, score, now)

        if want_expr:
            probs = evidence = None
            if face is not None:
                crop = aligned if aligned is not None else self._box_crop(frame, face)
                if crop is not None and crop.size:
                    probs = self._expression(crop)
                if self.landmarker is not None:
                    shapes = self._blendshapes(frame, face)
                    if shapes is not None:
                        self.last_tension = tension_from_blendshapes(shapes)
                        evidence = self.baseline.evidence(self.last_tension)
            self.last_fer, self.last_evidence = probs, evidence
            if probs is not None:
                self.smoother.confidence = float(np.max(probs))
            state = self.smoother.update_groups(fuse_groups(probs, evidence), now, face_seen=face is not None)
            msgs += self._expr_msg(state, now)
        return msgs

    def _enroll_step(self, embedding, face, aligned, n_faces, now) -> List[dict]:
        e = self.enrollment
        sharp = 0.0
        if aligned is not None:
            sharp = float(cv2.Laplacian(cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
        face_px = float(face[2]) if face is not None else 0.0
        e.offer(embedding, face_px, sharp, n_faces, now)
        if e.done():
            ok = self.db.enroll(e.uid, e.name, e.vectors)
            self.enrollment = None
            self.decider.reset()
            if not ok:
                return [{"type": "face_enroll", "action": "error", "user": e.uid,
                         "message": "Could not save the face template"}]
            return [{"type": "face_enroll", "action": "done", "user": e.uid, "name": e.name,
                     "progress": 1.0, "samples": len(e.vectors)}]
        if e.timed_out(now):
            self.enrollment = None
            return [{"type": "face_enroll", "action": "error", "user": e.uid,
                     "message": "Timed out - not enough clear face samples"}]
        return [{"type": "face_enroll", "action": "progress", "user": e.uid,
                 "progress": round(e.progress, 3), "message": e.message}]

    def _status_msg(self, status, user, score, now) -> List[dict]:
        key = (status, user)
        repeat = key == self.last_status_msg
        if repeat and now - self.last_status_sent < STATUS_REPEAT:
            return []
        self.last_status_msg, self.last_status_sent = key, now
        return [{"type": "face_status", "status": status, "user": user, "name": self.db.name(user),
                 "score": round(score, 3), "repeat": repeat}]

    def _expr_msg(self, state, now) -> List[dict]:
        repeat = state == self.last_expr_state
        if repeat and now - self.last_expr_sent < EXPRESSION_REPEAT:
            return []
        self.last_expr_state, self.last_expr_sent = state, now
        return [{"type": "expression", "state": state,
                 "smoothed": {k: round(v, 3) for k, v in self.smoother.ema.items()},
                 "confidence": round(self.smoother.confidence, 3),
                 "tension": None if self.last_tension is None else round(self.last_tension, 3),
                 "tension_baseline": round(self.baseline.level, 3), "repeat": repeat}]

    def disabled_status(self) -> dict:
        return {"type": "face_status", "status": "disabled", "user": None, "name": None,
                "score": 0.0, "repeat": False, "message": "; ".join(self.problems)}

    # ---------------------------------------------------------------- debug
    def draw(self, frame) -> None:
        """Debug overlay for the vision window (box + status, no saving)."""
        if cv2 is None:
            return
        if self.last_face is not None:
            x, y, w, h = (int(v) for v in self.last_face[:4])
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 180, 60), 2)
        d = self.decider
        label = f"Face: {d.status}"
        if d.user:
            label += f" {self.db.name(d.user)}"
        label += f" ({d.score:.2f})"
        if self.enrollment:
            label += f"  enrol {self.enrollment.progress * 100:.0f}%"
        cv2.putText(frame, label, (12, 144), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 200, 90), 1)
        e = self.smoother.ema
        cv2.putText(frame, f"Expression (estimate): {self.smoother.state}  "
                           f"pos {e['positive']:.2f} neu {e['neutral']:.2f} str {e['strained']:.2f}",
                    (12, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 200, 90), 1)


# ===========================================================================
# Command line: list / forget enrolled faces (privacy controls)
# ===========================================================================
def main():
    ap = argparse.ArgumentParser(description="AYATLA face templates")
    ap.add_argument("--list", action="store_true", help="list enrolled users")
    ap.add_argument("--forget", metavar="USER_ID", help="delete a user's face templates")
    args = ap.parse_args()
    db = FaceDB()
    if args.forget:
        print("deleted" if db.forget(args.forget) else f"{args.forget} is not enrolled")
    else:
        if not db.users:
            print("no enrolled faces")
        for uid, e in db.users.items():
            print(f"{uid}: {e['name']} - {len(e['vectors'])} templates, enrolled {e.get('enrolled')}")


if __name__ == "__main__":
    main()

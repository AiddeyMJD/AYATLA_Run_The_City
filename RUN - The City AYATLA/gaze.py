#!/usr/bin/env python3
"""
gaze.py - webcam gaze estimation for AYATLA (runs INSIDE vision.py).

No eye-tracking hardware and no second camera: vision.py hands every mirrored
RGB frame it already captured to GazeTracker.process().

Pipeline (one frame)
  0. Pose-guided face crop: at play distance the face is small in a 1280x720
     frame and Face Mesh's (short-range) face detector misses it, so the head
     box is taken from the Pose landmarks vision.py ALREADY computed (nose,
     eyes, ears), cropped and enlarged to FACE_CROP_PX.
  1. MediaPipe Face Mesh with refine_landmarks=True on that crop -> 478
     landmarks, of which 468-477 are the two irises (MediaPipe Iris); they are
     mapped back to full-frame pixels.
  2. Eye-in-head features: iris centre relative to the eye corners, in eye
     widths (horizontal h, vertical v), plus head-pose proxies from the face
     mesh (yaw: nose vs. cheeks, pitch: nose vs. eye line and chin).
  3. Confidence 0..1: eye openness (blinks), eye size in pixels (distance /
     resolution), left/right eye agreement and how far the head is from the
     pose it had during calibration.
  4. A per-player calibration (9 targets + 4 validation targets shown by the
     game) fits a regularised 2nd-order polynomial (ridge regression) from the
     features to normalised game-canvas coordinates (0..1, 0..1).
  5. A One Euro filter smooths the estimate; low-confidence frames are not
     used, and after GAZE_HOLD_SECONDS without a usable frame the gaze is
     reported as invalid.

Hub messages (all JSON lines, see VISION_README.md / GAZE_README.md)
  vision -> game  {"type":"gaze","x":0.51,"y":0.63,"conf":0.74,"valid":true}
                  {"type":"gaze_calibration","phase":"collect","index":2,"total":13,
                   "target":[0.5,0.1],"progress":0.4,"face":true, ...}
                  {"type":"gaze_status","available":true,"calibrated":true,...}
  game -> vision  {"type":"gaze_command","action":"restart"}
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
GAZE_LOG_DIR = BASE_DIR / "logs" / "gaze"

# ---------------------------------------------------------------------------
# Face Mesh landmark ids (refine_landmarks=True). The frame is mirrored, so the
# eyes are named by IMAGE side (A = image-left, B = image-right) on purpose.
# ---------------------------------------------------------------------------
EYE_A = {"outer": 33, "inner": 133, "top": 159, "bottom": 145, "iris": 468, "ring": (469, 470, 471, 472)}
EYE_B = {"outer": 263, "inner": 362, "top": 386, "bottom": 374, "iris": 473, "ring": (474, 475, 476, 477)}
NOSE_TIP, CHIN, CHEEK_A, CHEEK_B = 1, 152, 234, 454

# ---------------------------------------------------------------------------
# Tuning (all documented in GAZE_README.md)
# ---------------------------------------------------------------------------
# Calibration targets in normalised game-canvas coordinates (x right, y down).
# Centre first, then the ring; the game draws them where vision says.
CALIBRATION_TARGETS = [(0.5, 0.5), (0.1, 0.1), (0.5, 0.1), (0.9, 0.1), (0.9, 0.5),
                       (0.9, 0.9), (0.5, 0.9), (0.1, 0.9), (0.1, 0.5)]
# Validation targets are NOT used for fitting: they measure real accuracy.
VALIDATION_TARGETS = [(0.3, 0.3), (0.7, 0.3), (0.7, 0.7), (0.3, 0.7)]
SETTLE_SECONDS = 0.9        # the eyes jump to the new dot; these frames are ignored
COLLECT_SECONDS = 1.1       # frames recorded while the player fixates the dot
COLLECT_EXTRA_SECONDS = 1.5 # extra time if too few usable frames (blink, face lost)
MIN_TARGET_SAMPLES = 8      # fewer usable frames -> the target is skipped
MIN_TARGETS_FOR_FIT = 7     # of the 9 calibration targets
RIDGE_LAMBDAS = (0.01, 0.1, 1.0, 10.0, 100.0)   # picked by leave-one-target-out CV
CANVAS_ASPECT = 16 / 9      # game canvas is 1920x1080; errors use this aspect

# Quality labels from the VALIDATION error (fraction of the screen width).
QUALITY_GOOD = 0.08
QUALITY_FAIR = 0.15
ADAPT_MAX_ERROR = 0.15      # the game only adapts the UI if validation error <= this

# Confidence
OPEN_CLOSED, OPEN_OPEN = 0.12, 0.22   # eye openness (lid gap / eye width): blink -> 0
EYE_PX_LOW, EYE_PX_HIGH = 6.0, 18.0   # eye width in pixels: small eyes = less reliable
EYE_DISAGREE = 0.25                   # |h_left - h_right| that zeroes the agreement term
POSE_TOLERANCE = 2.5                  # head-pose distance (in calibration std units)
MIN_CONF = 0.30                       # below this a frame is not used
GAZE_HOLD_SECONDS = 0.4               # keep the last estimate this long, then invalid
SEND_HZ = 15.0                        # gaze messages per second
STATUS_SECONDS = 2.0                  # gaze_status heartbeat
MODEL_REUSE_SECONDS = 30 * 60         # a crashed+restarted vision reloads a recent model

# One Euro filter (Casiez et al., CHI 2012), units = canvas fraction
EURO_MIN_CUTOFF = 0.8
EURO_BETA = 0.4
EURO_D_CUTOFF = 1.0

# Pose-guided face crop (step 0)
FACE_CROP_PX = 320          # crop is resized to this square before Face Mesh
FACE_CROP_EARS = 2.4        # crop side = this x ear-to-ear distance ...
FACE_CROP_EYES = 5.0        # ... or this x eye-to-eye distance (whichever is larger)
FACE_CROP_MIN_PX = 64       # never smaller than this (camera pixels)
FACE_CROP_SMOOTH = 0.5      # EMA on the crop box (steadier landmarks)

# Contexts in which gaze is streamed to the game (heatmap + adaptation).
STREAM_CONTEXTS = frozenset({"PLAYING", "MAIN_MENU", "PAUSED", "GAME_OVER", "SETTINGS",
                             "PLAYER_MODE", "GESTURE_GUIDE"})
CAL_CONTEXT = "GAZE_CALIBRATION"


def clamp(v, lo=0.0, hi=1.0):
    return max(lo, min(hi, v))


# ---------------------------------------------------------------------------
# 1-2. Landmarks -> features
# ---------------------------------------------------------------------------
def landmarks_to_pixels(face_landmarks, width: int, height: int, x0: float = 0.0,
                        y0: float = 0.0) -> np.ndarray:
    """478 x 2 array in PIXELS of the full camera frame. For a crop, width/
    height are the crop size in camera pixels and (x0, y0) its corner."""
    return np.array([(x0 + p.x * width, y0 + p.y * height) for p in face_landmarks.landmark], dtype=float)


def face_box_from_pose(pose_landmarks, width: int, height: int) -> Optional[Tuple[float, float, float]]:
    """(centre x, centre y, side) of a square head box in pixels, from the
    MediaPipe Pose face points (0 nose, 2/5 eyes, 7/8 ears), or None."""
    if pose_landmarks is None:
        return None

    def pt(i, vis=0.3):
        lm = pose_landmarks[i]
        if getattr(lm, "visibility", 1.0) < vis:
            return None
        return np.array([lm.x * width, lm.y * height])

    nose, le, re, lear, rear = pt(0, 0.5), pt(2), pt(5), pt(7), pt(8)
    if nose is None or le is None or re is None:
        return None
    side = FACE_CROP_EYES * float(np.linalg.norm(le - re))
    if lear is not None and rear is not None:
        side = max(side, FACE_CROP_EARS * float(np.linalg.norm(lear - rear)))
    centre = (nose + (le + re) / 2) / 2
    return float(centre[0]), float(centre[1]), max(side, FACE_CROP_MIN_PX)


def eye_metrics(P: np.ndarray, eye: dict, u: np.ndarray, v: np.ndarray) -> dict:
    """Iris position inside one eye, in eye widths, along the inter-ocular axis
    u (horizontal) and its normal v (vertical, pointing down)."""
    outer, inner = P[eye["outer"]], P[eye["inner"]]
    width = float(np.linalg.norm(inner - outer))
    mid = (outer + inner) / 2
    iris = (P[eye["iris"]] + P[list(eye["ring"])].mean(axis=0)) / 2
    d = iris - mid
    width = max(width, 1e-6)
    return {
        "h": float(d @ u) / width,
        "v": float(d @ v) / width,
        "open": float(np.linalg.norm(P[eye["top"]] - P[eye["bottom"]])) / width,
        "width_px": width,
        "iris_px": iris,
    }


def extract_features(P: np.ndarray, width: int, height: int) -> Optional[dict]:
    """Per-frame gaze features from Face Mesh pixel landmarks, or None."""
    if P.shape[0] < 478:
        return None                      # refine_landmarks=False: no iris points
    axis = P[EYE_B["outer"]] - P[EYE_A["outer"]]
    n = float(np.linalg.norm(axis))
    if n < 1e-6:
        return None
    u = axis / n                         # image-left eye -> image-right eye
    v = np.array([-u[1], u[0]])          # perpendicular, pointing down in the image
    a, b = eye_metrics(P, EYE_A, u, v), eye_metrics(P, EYE_B, u, v)
    wa, wb = a["width_px"], b["width_px"]
    # The eye that is bigger in the picture (closer / facing the camera) counts more.
    h = (a["h"] * wa + b["h"] * wb) / (wa + wb)
    gv = (a["v"] * wa + b["v"] * wb) / (wa + wb)

    cheeks_mid = (P[CHEEK_A] + P[CHEEK_B]) / 2
    face_w = max(float(np.linalg.norm(P[CHEEK_B] - P[CHEEK_A])), 1e-6)
    yaw = float((P[NOSE_TIP] - cheeks_mid) @ u) / face_w
    eye_mid = (P[EYE_A["outer"]] + P[EYE_B["outer"]]) / 2
    chin_drop = max(float((P[CHIN] - eye_mid) @ v), 1e-6)
    pitch = float((P[NOSE_TIP] - eye_mid) @ v) / chin_drop
    return {
        "h": h, "v": gv, "yaw": yaw, "pitch": pitch,
        "roll": math.atan2(u[1], u[0]),
        "open": min(a["open"], b["open"]) if min(wa, wb) > 0 else 0.0,
        "open_mean": (a["open"] + b["open"]) / 2,
        "eye_px": (wa + wb) / 2,
        "disagree": abs(a["h"] - b["h"]),
        "face_x": float(cheeks_mid[0]) / width, "face_y": float(cheeks_mid[1]) / height,
        "face_scale": face_w / width,
        "iris_a": a["iris_px"], "iris_b": b["iris_px"],
    }


FEATURE_KEYS = ("h", "v", "yaw", "pitch")          # regression inputs
POSE_KEYS = ("yaw", "pitch", "face_x", "face_y", "face_scale")   # pose-range check


def feature_vector(f: dict) -> np.ndarray:
    return np.array([f[k] for k in FEATURE_KEYS], dtype=float)


# ---------------------------------------------------------------------------
# 3. Confidence
# ---------------------------------------------------------------------------
def frame_confidence(f: Optional[dict], pose_stats: Optional[dict] = None) -> Tuple[float, str]:
    """(confidence 0..1, main reason it is low)."""
    if f is None:
        return 0.0, "no face"
    c_open = clamp((f["open"] - OPEN_CLOSED) / (OPEN_OPEN - OPEN_CLOSED))
    c_res = clamp((f["eye_px"] - EYE_PX_LOW) / (EYE_PX_HIGH - EYE_PX_LOW))
    c_agree = clamp(1.0 - f["disagree"] / EYE_DISAGREE)
    c_pose = 1.0
    if pose_stats:
        z = [(f[k] - pose_stats["mean"][k]) / pose_stats["std"][k] for k in POSE_KEYS]
        d = math.sqrt(sum(x * x for x in z) / len(z))
        c_pose = clamp(1.0 - max(0.0, d - 1.0) / (POSE_TOLERANCE - 1.0))
    conf = c_open * (0.4 + 0.6 * c_res) * (0.5 + 0.5 * c_agree) * c_pose
    terms = {"blink / eyes closed": c_open, "eyes too small (too far)": c_res,
             "eyes disagree": c_agree, "head moved since calibration": c_pose}
    reason = min(terms, key=terms.get)
    return float(conf), (reason if terms[reason] < 0.7 else "ok")


# ---------------------------------------------------------------------------
# 4. Mapping: ridge regression on 2nd-order polynomial features
# ---------------------------------------------------------------------------
def design_matrix(Z: np.ndarray) -> np.ndarray:
    """[1, z, z^2, h*v, h*yaw, v*pitch] from standardised features z (n x 4)."""
    ones = np.ones((Z.shape[0], 1))
    inter = np.column_stack([Z[:, 0] * Z[:, 1], Z[:, 0] * Z[:, 2], Z[:, 1] * Z[:, 3]])
    return np.hstack([ones, Z, Z ** 2, inter])


class GazeModel:
    """Features -> normalised canvas point. Serialisable to JSON."""

    def __init__(self, mean, std, weights, lam, pose_stats, info=None):
        self.mean = np.asarray(mean, float)
        self.std = np.asarray(std, float)
        self.weights = np.asarray(weights, float)      # (terms, 2)
        self.lam = float(lam)
        self.pose_stats = pose_stats
        self.info = info or {}

    def predict(self, F: np.ndarray) -> np.ndarray:
        F = np.atleast_2d(F)
        return design_matrix((F - self.mean) / self.std) @ self.weights

    def to_json(self) -> dict:
        return {"format": "ayatla-gaze-model v1", "features": list(FEATURE_KEYS),
                "mean": self.mean.tolist(), "std": self.std.tolist(),
                "weights": self.weights.tolist(), "lambda": self.lam,
                "pose_stats": self.pose_stats, "info": self.info}

    @classmethod
    def from_json(cls, d: dict) -> "GazeModel":
        if d.get("format") != "ayatla-gaze-model v1":
            raise ValueError("unknown gaze model format")
        return cls(d["mean"], d["std"], d["weights"], d["lambda"], d["pose_stats"], d.get("info"))


def _ridge(X: np.ndarray, Y: np.ndarray, lam: float) -> np.ndarray:
    reg = lam * np.eye(X.shape[1])
    reg[0, 0] = 0.0                              # do not shrink the intercept
    return np.linalg.solve(X.T @ X + reg, X.T @ Y)


def screen_error(pred, target) -> np.ndarray:
    """Euclidean error as a FRACTION OF THE SCREEN WIDTH (y scaled by 9/16)."""
    d = np.atleast_2d(pred) - np.atleast_2d(target)
    return np.hypot(d[:, 0], d[:, 1] / CANVAS_ASPECT)


def fit_gaze_model(samples: Dict[int, dict]) -> Tuple[Optional[GazeModel], dict]:
    """samples: target index -> {"target": (x, y), "features": [feature dicts]}.
    Returns (model or None, report). The ridge strength is chosen by
    leave-one-target-out cross-validation (an honest, pessimistic error)."""
    rows, targets, groups, pose_rows = [], [], [], []
    for idx, s in samples.items():
        feats = s["features"]
        F = np.array([feature_vector(f) for f in feats])
        # Drop outlier frames (e.g. a glance away) with a median/MAD rule.
        med = np.median(F, axis=0)
        mad = np.median(np.abs(F - med), axis=0) + 1e-6
        keep = np.all(np.abs(F - med) / mad < 4.0, axis=1)
        if keep.sum() < MIN_TARGET_SAMPLES // 2:
            keep[:] = True
        for f, k in zip(feats, keep):
            if k:
                rows.append(feature_vector(f))
                targets.append(s["target"])
                groups.append(idx)
                pose_rows.append([f[k2] for k2 in POSE_KEYS])
    report = {"targets_used": len(samples), "frames_used": len(rows)}
    if len(samples) < MIN_TARGETS_FOR_FIT:
        report["error"] = f"only {len(samples)} of {len(CALIBRATION_TARGETS)} targets had usable frames"
        return None, report
    F, T, G = np.array(rows), np.array(targets, float), np.array(groups)
    mean, std = F.mean(axis=0), F.std(axis=0) + 1e-6
    X = design_matrix((F - mean) / std)

    best = None
    for lam in RIDGE_LAMBDAS:
        errs = []
        for g in np.unique(G):
            tr, te = G != g, G == g
            W = _ridge(X[tr], T[tr], lam)
            pred = np.median(X[te] @ W, axis=0)          # one estimate per held-out target
            errs.append(float(screen_error(pred, T[te][0])[0]))
        cv = float(np.mean(errs))
        if best is None or cv < best[1]:
            best = (lam, cv, errs)
    lam, cv, errs = best
    W = _ridge(X, T, lam)
    train = float(np.mean(screen_error(X @ W, T)))
    P = np.array(pose_rows)
    # The head barely moves during calibration, so each spread gets a floor
    # (yaw, pitch, face_x, face_y, face_scale); otherwise any tiny move would
    # count as "far from the calibrated pose".
    floors = (0.04, 0.04, 0.05, 0.05, 0.01)
    pose_stats = {
        "mean": {k: float(P[:, i].mean()) for i, k in enumerate(POSE_KEYS)},
        "std": {k: float(max(P[:, i].std(), floors[i])) for i, k in enumerate(POSE_KEYS)},
    }
    report.update({"lambda": lam, "cv_error": cv, "cv_error_max": float(np.max(errs)),
                   "train_error": train})
    model = GazeModel(mean, std, W, lam, pose_stats, info=dict(report))
    return model, report


def quality_label(err: Optional[float]) -> str:
    if err is None:
        return "unknown"
    return "good" if err <= QUALITY_GOOD else "fair" if err <= QUALITY_FAIR else "poor"


# ---------------------------------------------------------------------------
# 5. Smoothing
# ---------------------------------------------------------------------------
class OneEuro:
    """One Euro filter for one value (Casiez, Roussel & Vogel, CHI 2012)."""

    def __init__(self, min_cutoff=EURO_MIN_CUTOFF, beta=EURO_BETA, d_cutoff=EURO_D_CUTOFF):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = self.dx = self.t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self):
        self.x = self.dx = self.t = None

    def __call__(self, x: float, t: float) -> float:
        if self.t is None or t <= self.t:
            self.x, self.dx, self.t = x, 0.0, t
            return x
        dt = t - self.t
        dx = (x - self.x) / dt
        self.dx += self._alpha(self.d_cutoff, dt) * (dx - self.dx)
        cutoff = self.min_cutoff + self.beta * abs(self.dx)
        self.x += self._alpha(cutoff, dt) * (x - self.x)
        self.t = t
        return self.x


# ---------------------------------------------------------------------------
# Calibration procedure (vision drives the timing; the game only draws)
# ---------------------------------------------------------------------------
class GazeCalibrator:
    def __init__(self, validate: bool = True):
        self.validate = validate
        self.reset()

    def reset(self):
        self.running = False
        self.result = None           # final message dict once finished
        self.points: List[Tuple[str, Tuple[float, float]]] = []
        self.index = 0
        self.phase_start = 0.0
        self.collected: Dict[int, dict] = {}
        self.current: List[dict] = []
        self.model: Optional[GazeModel] = None
        self.fit_report: dict = {}

    def start(self, now: float):
        self.reset()
        self.points = [("calibrate", p) for p in CALIBRATION_TARGETS]
        if self.validate:
            self.points += [("validate", p) for p in VALIDATION_TARGETS]
        self.running = True
        self.phase_start = now

    @property
    def total(self):
        return len(self.points)

    def update(self, feats: Optional[dict], conf_basic: float, now: float) -> Optional[dict]:
        """Advance one frame. Returns a gaze_calibration message (every frame
        while running; the caller throttles) or the final result once."""
        if not self.running:
            return None
        kind, target = self.points[self.index]
        elapsed = now - self.phase_start
        phase = "settle" if elapsed < SETTLE_SECONDS else "collect"
        if phase == "collect" and feats is not None and conf_basic >= MIN_CONF:
            self.current.append(feats)
        enough = len(self.current) >= MIN_TARGET_SAMPLES
        end_normal = elapsed >= SETTLE_SECONDS + COLLECT_SECONDS
        end_hard = elapsed >= SETTLE_SECONDS + COLLECT_SECONDS + COLLECT_EXTRA_SECONDS
        if (end_normal and enough) or end_hard:
            if enough:
                self.collected[self.index] = {"kind": kind, "target": target, "features": list(self.current)}
            self.current = []
            self.index += 1
            self.phase_start = now
            if kind == "calibrate" and (self.index == len(CALIBRATION_TARGETS)):
                self._fit()
                if self.model is None:
                    return self._finish(now)
            if self.index >= self.total:
                return self._finish(now)
            kind, target = self.points[self.index]
            phase, elapsed = "settle", 0.0
        span = SETTLE_SECONDS + COLLECT_SECONDS
        return {"type": "gaze_calibration", "phase": phase, "kind": kind, "index": self.index,
                "total": self.total, "target": [round(target[0], 4), round(target[1], 4)],
                "progress": round(clamp(elapsed / span), 3), "face": feats is not None,
                "samples": len(self.current), "done": False}

    def _fit(self):
        cal = {i: s for i, s in self.collected.items() if s["kind"] == "calibrate"}
        self.model, self.fit_report = fit_gaze_model(cal)

    def _finish(self, now: float) -> dict:
        self.running = False
        msg = {"type": "gaze_calibration", "phase": "done", "done": True, "index": self.total,
               "total": self.total}
        if self.model is None:
            msg.update({"ok": False, "reason": self.fit_report.get("error", "fit failed"),
                        "quality": "failed"})
            self.result = msg
            return msg
        val = [s for s in self.collected.values() if s["kind"] == "validate"]
        val_err = None
        if val:
            errs = []
            for s in val:
                F = np.array([feature_vector(f) for f in s["features"]])
                pred = np.median(self.model.predict(F), axis=0)
                errs.append(float(screen_error(pred, s["target"])[0]))
            val_err = float(np.mean(errs))
            self.model.info["validation_error"] = val_err
            self.model.info["validation_errors"] = errs
        err = val_err if val_err is not None else self.fit_report["cv_error"]
        self.model.info["quality"] = quality_label(err)
        msg.update({
            "ok": True, "quality": quality_label(err),
            "validation_error": None if val_err is None else round(val_err, 4),
            "cv_error": round(self.fit_report["cv_error"], 4),
            "train_error": round(self.fit_report["train_error"], 4),
            "error_px": round(err * 1920),          # on the 1920-wide game canvas
            "targets_used": self.fit_report["targets_used"],
            "adapt_ok": err <= ADAPT_MAX_ERROR,
        })
        self.result = msg
        return msg

    def raw_samples(self) -> list:
        """Everything recorded (for the evidence log)."""
        out = []
        for i, s in sorted(self.collected.items()):
            for f in s["features"]:
                out.append({"index": i, "kind": s["kind"], "target": list(s["target"]),
                            **{k: round(float(f[k]), 5) for k in FEATURE_KEYS + POSE_KEYS},
                            "open": round(float(f["open"]), 4), "eye_px": round(float(f["eye_px"]), 2)})
        return out


# ---------------------------------------------------------------------------
# The object vision.py uses
# ---------------------------------------------------------------------------
class GazeTracker:
    """Owns one Face Mesh, the calibration, the model, the filter and the
    outgoing gaze messages. process() is called once per camera frame with the
    SAME mirrored RGB frame that Pose and Hands use."""

    def __init__(self, validate: bool = True, every_n: int = 1, log_dir: Path = GAZE_LOG_DIR):
        import mediapipe as mp            # imported here so tests can run without it
        self.mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False, max_num_faces=1, refine_landmarks=True,
            min_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.calibrator = GazeCalibrator(validate=validate)
        self.model: Optional[GazeModel] = None
        self.model_quality = "none"
        self.adapt_ok = False
        self.fx, self.fy = OneEuro(), OneEuro()
        self.every_n = max(1, int(every_n))
        self.frame_no = 0
        self.log_dir = Path(log_dir)
        self.profile = "guest"
        self.last_context = ""
        self.last_valid = -1e9
        self.last_send = 0.0
        self.last_cal_send = 0.0
        self.last_status = 0.0
        self.point: Optional[Tuple[float, float]] = None     # smoothed estimate
        self.conf = 0.0
        self.reason = "not started"
        self.features: Optional[dict] = None
        self.face_landmarks = None      # latest Face Mesh result (Tiko can reuse it)
        self.face_box = None            # smoothed pose-guided crop (cx, cy, side)
        self.proc_ms = 0.0
        self._try_reload()

    # ---- persistence ------------------------------------------------------
    def _model_path(self):
        return self.log_dir / f"latest_model_{self.profile}.json"

    def _try_reload(self):
        """After a crash the launcher restarts vision: reuse a recent model."""
        path = self._model_path()
        try:
            if path.exists() and time.time() - path.stat().st_mtime < MODEL_REUSE_SECONDS:
                data = json.loads(path.read_text(encoding="utf-8"))
                self.model = GazeModel.from_json(data)
                self.model_quality = self.model.info.get("quality", "unknown")
                err = self.model.info.get("validation_error", self.model.info.get("cv_error"))
                self.adapt_ok = err is not None and err <= ADAPT_MAX_ERROR
                print(f"[gaze] reloaded recent calibration for {self.profile} ({self.model_quality})")
        except (OSError, ValueError, KeyError) as exc:
            print(f"[gaze] could not reload {path.name}: {exc}")

    def _save(self, result: dict):
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S")
            record = {"profile": self.profile, "time": stamp, "result": result,
                      "model": self.model.to_json() if self.model else None,
                      "samples": self.calibrator.raw_samples()}
            (self.log_dir / f"calibration_{stamp}_{self.profile}.json").write_text(
                json.dumps(record, indent=1), encoding="utf-8")
            if self.model:
                self._model_path().write_text(json.dumps(self.model.to_json()), encoding="utf-8")
        except OSError as exc:
            print(f"[gaze] could not save calibration: {exc}")

    # ---- main entry -------------------------------------------------------
    def handle_command(self, cmd: dict, now: float):
        if cmd.get("action") == "restart":
            self.calibrator.start(now)
            self.fx.reset(); self.fy.reset()
            print("[gaze] calibration restarted")
        elif cmd.get("action") == "clear":
            self.model, self.model_quality, self.adapt_ok = None, "none", False

    def set_profile(self, state: dict):
        user = state.get("user") if state.get("mode") == "bluetooth" else None
        profile = "".join(ch for ch in str(user or "guest") if ch.isalnum() or ch in "-_") or "guest"
        if profile != self.profile:
            self.profile = profile
            self.model, self.model_quality, self.adapt_ok = None, "none", False
            self._try_reload()

    def _face_crop(self, rgb, pose_landmarks):
        """Pose-guided head crop -> (crop RGB, x0, y0, side) or the full frame."""
        import cv2
        h, w = rgb.shape[:2]
        box = face_box_from_pose(pose_landmarks, w, h)
        if box is None:
            self.face_box = None
            return rgb, 0.0, 0.0, None
        if self.face_box is not None:
            a = FACE_CROP_SMOOTH
            box = tuple(a * n + (1 - a) * o for n, o in zip(box, self.face_box))
        self.face_box = box
        cx, cy, side = box
        side = min(side, w, h)
        x0 = int(round(min(max(cx - side / 2, 0), w - side)))
        y0 = int(round(min(max(cy - side / 2, 0), h - side)))
        side = int(round(side))
        crop = rgb[y0:y0 + side, x0:x0 + side]
        crop = cv2.resize(crop, (FACE_CROP_PX, FACE_CROP_PX), interpolation=cv2.INTER_LINEAR)
        return crop, float(x0), float(y0), float(side)

    def process(self, rgb, now: float, state: dict, pose_landmarks=None) -> List[dict]:
        """Run on one frame; returns the hub messages to send now.
        pose_landmarks: vision.py's Pose result for the same frame (used for
        the face crop; without it Face Mesh runs on the whole frame)."""
        out: List[dict] = []
        context = str(state.get("context", ""))
        self.set_profile(state)
        if context != self.last_context:
            if context == CAL_CONTEXT:
                self.calibrator.start(now)
                self.fx.reset(); self.fy.reset()
            elif self.last_context == CAL_CONTEXT and self.calibrator.running:
                self.calibrator.reset()        # left mid-way: discard
            self.last_context = context

        if now - self.last_status >= STATUS_SECONDS:
            self.last_status = now
            out.append(self.status_message())

        self.frame_no += 1
        calibrating = context == CAL_CONTEXT and self.calibrator.running
        streaming = self.model is not None and context in STREAM_CONTEXTS
        if not (calibrating or streaming):
            self.features, self.face_landmarks = None, None
            return out
        if not calibrating and self.frame_no % self.every_n:
            return out

        t0 = time.perf_counter()
        h, w = rgb.shape[:2]
        crop, x0, y0, side = self._face_crop(rgb, pose_landmarks)
        res = self.mesh.process(crop)
        self.proc_ms = (time.perf_counter() - t0) * 1000
        feats = None
        self.face_landmarks = res.multi_face_landmarks[0] if res.multi_face_landmarks else None
        if self.face_landmarks is not None:
            cw, ch = (side, side) if side else (w, h)
            P = landmarks_to_pixels(self.face_landmarks, cw, ch, x0, y0)   # camera pixels
            feats = extract_features(P, w, h)
        self.features = feats

        if calibrating:
            conf, self.reason = frame_confidence(feats, None)
            self.conf = conf
            msg = self.calibrator.update(feats, conf, now)
            if msg and msg.get("done"):
                if self.calibrator.model is not None:
                    self.model = self.calibrator.model
                    self.model_quality = msg["quality"]
                    self.adapt_ok = bool(msg.get("adapt_ok"))
                self._save(msg)
                print(f"[gaze] calibration finished: {msg}")
                out.append(msg)
                out.append(self.status_message())
            elif msg and now - self.last_cal_send >= 0.1:
                self.last_cal_send = now
                out.append(msg)
            return out

        # ---- streaming
        conf, self.reason = frame_confidence(feats, self.model.pose_stats if self.model else None)
        self.conf = conf
        if feats is not None and conf >= MIN_CONF:
            x, y = self.model.predict(feature_vector(feats))[0]
            x, y = clamp(float(x), -0.1, 1.1), clamp(float(y), -0.1, 1.1)
            self.point = (self.fx(x, now), self.fy(y, now))
            self.last_valid = now
        valid = self.point is not None and now - self.last_valid <= GAZE_HOLD_SECONDS
        if not valid and self.point is not None and now - self.last_valid > 1.0:
            self.fx.reset(); self.fy.reset()       # long gap: do not drag old values in
            self.point = None
        if now - self.last_send >= 1.0 / SEND_HZ:
            self.last_send = now
            msg = {"type": "gaze", "valid": bool(valid), "conf": round(conf, 3)}
            if valid:
                msg.update({"x": round(self.point[0], 4), "y": round(self.point[1], 4)})
            else:
                msg["reason"] = self.reason
            out.append(msg)
        return out

    def status_message(self) -> dict:
        info = self.model.info if self.model else {}
        return {"type": "gaze_status", "available": True, "calibrated": self.model is not None,
                "quality": self.model_quality, "adapt_ok": bool(self.adapt_ok),
                "validation_error": info.get("validation_error"), "profile": self.profile,
                "proc_ms": round(self.proc_ms, 1)}

    def reset_tracking(self):
        """Camera switched: forget the filter (the model stays)."""
        self.fx.reset(); self.fy.reset()
        self.point = None

    def close(self):
        self.mesh.close()

    # ---- debug drawing (vision window) ------------------------------------
    def draw(self, frame):
        import cv2
        f = self.features
        h, w = frame.shape[:2]
        if self.face_box is not None:
            cx, cy, side = self.face_box
            cv2.rectangle(frame, (int(cx - side / 2), int(cy - side / 2)),
                          (int(cx + side / 2), int(cy + side / 2)), (0, 200, 255), 1)
        if f is not None:
            for key in ("iris_a", "iris_b"):
                cx, cy = int(f[key][0]), int(f[key][1])
                cv2.circle(frame, (cx, cy), 4, (0, 255, 255), -1)
        # little screen inset with the current estimate
        iw, ih = 192, 108
        x0, y0 = w - iw - 12, 140
        cv2.rectangle(frame, (x0, y0), (x0 + iw, y0 + ih), (230, 230, 230), 1)
        if self.calibrator.running and self.calibrator.index < self.calibrator.total:
            tx, ty = self.calibrator.points[self.calibrator.index][1]
            cv2.circle(frame, (x0 + int(tx * iw), y0 + int(ty * ih)), 5, (255, 140, 140), -1)
        if self.point is not None:
            px, py = clamp(self.point[0]), clamp(self.point[1])
            cv2.circle(frame, (x0 + int(px * iw), y0 + int(py * ih)), 6, (60, 220, 60), 2)
        label = (f"Gaze: {self.model_quality} conf {self.conf:.2f} ({self.reason}) "
                 f"{self.proc_ms:.0f} ms" + ("  CALIBRATING" if self.calibrator.running else ""))
        cv2.putText(frame, label, (12, 144), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)

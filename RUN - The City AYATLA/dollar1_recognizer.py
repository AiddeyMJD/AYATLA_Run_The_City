"""
dollar1_recognizer.py - Pure-Python $1 Unistroke Recognizer for AYATLA Phase IV.

Implements the complete $1 Unistroke Recognizer algorithm of Wobbrock, Wilson,
and Li (UIST 2007) using only the Python standard library, extended with:

  * Optional orientation-preserving matching (essential for directional actions
    such as jump/squat or lean_left/lean_right, where direction IS the meaning).
  * Optional uniform (aspect-ratio-preserving) scaling (avoids amplifying small
    cross-axis noise on straight-line strokes such as swipes or leans).
  * Part A: SkeletonTrajectoryExtractor & SkeletonActionRecognizer
      Converts MediaPipe Pose landmark streams (or the project's existing
      templates/*.json upper-body recordings) into normalized 2D unistroke
      trajectories and classifies them with $1.
  * Part B: ObjectTrajectoryTracker & ObjectActionRecognizer
      Ingests tracked physical-object coordinates from Anas's YOLO tracker
      (normalized or pixel space, centroid or bounding box, multi-object
      track_id buffers) and classifies MOVEMENT PATTERNS with $1 independently
      of the detected object class.

Every recognition call returns a structured ActionResult containing the full
pipeline metadata (raw points, resampled points, path length, duration, best
template distance, normalized confidence score in [0, 1], per-class scores,
and accept/reject status).
"""

from __future__ import annotations

import json
import math
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, Iterable, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Classic $1 Unistroke Recognizer constants (Wobbrock, Wilson, & Li, 2007)
# ---------------------------------------------------------------------------
NUM_POINTS = 64
SQUARE_SIZE = 250.0
ORIGIN = (0.0, 0.0)
DIAGONAL = math.sqrt(SQUARE_SIZE * SQUARE_SIZE + SQUARE_SIZE * SQUARE_SIZE)
HALF_DIAGONAL = 0.5 * DIAGONAL
ANGLE_RANGE = math.radians(45.0)
ANGLE_PRECISION = math.radians(2.0)
PHI = 0.5 * (-1.0 + math.sqrt(5.0))  # Golden ratio (~0.6180339887)

# Orientation-preserving search window (used when rotation_invariant=False)
DIRECTIONAL_ANGLE_RANGE = math.radians(15.0)

# Trajectory gating defaults
DEFAULT_SCORE_THRESHOLD = 0.72
SKELETON_MIN_POINTS = 12
SKELETON_MIN_PATH = 0.65         # shoulder widths (aspect-corrected; filters micro-jitter)
# YOLO runs on every 2nd-3rd frame, so an object is seen only ~4-6 times a second on a
# laptop; a 1-2 s circle then has just 5-9 samples (8 never matched in a simulation).
OBJECT_MIN_POINTS = 5
OBJECT_MIN_PATH_NORM = 0.14      # fraction of frame width/height (normalized [0..1])
OBJECT_IDLE_SECONDS = 0.35       # pause duration that ends an object gesture stroke
OBJECT_STALE_SECONDS = 1.5       # drop track buffer if unseen for this long
OBJECT_COOLDOWN_SECONDS = 0.8    # prevent duplicate triggers for same track/action

Point2D = Tuple[float, float]


# ---------------------------------------------------------------------------
# Core geometric helpers (classic $1 pipeline steps)
# ---------------------------------------------------------------------------
def distance(p1: Point2D, p2: Point2D) -> float:
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


def path_length(points: Sequence[Point2D]) -> float:
    if len(points) < 2:
        return 0.0
    return sum(distance(points[i - 1], points[i]) for i in range(1, len(points)))


def centroid(points: Sequence[Point2D]) -> Point2D:
    n = len(points)
    if n == 0:
        return (0.0, 0.0)
    return (sum(p[0] for p in points) / n, sum(p[1] for p in points) / n)


def bounding_box(points: Sequence[Point2D]) -> Tuple[float, float, float, float]:
    """Return (min_x, min_y, width, height)."""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    return (min_x, min_y, max_x - min_x, max_y - min_y)


# Step 1: Resample to N equidistant points along the path.
def resample(points: Sequence[Point2D], n: int = NUM_POINTS) -> List[Point2D]:
    if len(points) < 2 or n < 2:
        return list(points)
    total = path_length(points)
    if total < 1e-9:
        return [points[0]] * n
    pts: List[Point2D] = list(points)
    interval = total / (n - 1)
    accum = 0.0
    new_points: List[Point2D] = [pts[0]]
    i = 1
    while i < len(pts):
        d = distance(pts[i - 1], pts[i])
        if d > 1e-12 and (accum + d) >= interval:
            t = (interval - accum) / d
            qx = pts[i - 1][0] + t * (pts[i][0] - pts[i - 1][0])
            qy = pts[i - 1][1] + t * (pts[i][1] - pts[i - 1][1])
            q = (qx, qy)
            new_points.append(q)
            pts.insert(i, q)  # 'q' becomes the next segment start
            accum = 0.0
            i += 1
        else:
            accum += d
            i += 1
    # Guard against floating-point rounding leaving n-1 points.
    while len(new_points) < n:
        new_points.append(pts[-1])
    return new_points[:n]


# Step 2: Rotate once based on the indicative angle (centroid -> first point).
def indicative_angle(points: Sequence[Point2D]) -> float:
    c = centroid(points)
    return math.atan2(c[1] - points[0][1], c[0] - points[0][0])


def rotate_by(points: Sequence[Point2D], radians: float) -> List[Point2D]:
    c = centroid(points)
    cos_a = math.cos(radians)
    sin_a = math.sin(radians)
    out: List[Point2D] = []
    for x, y in points:
        dx, dy = x - c[0], y - c[1]
        out.append((dx * cos_a - dy * sin_a + c[0], dx * sin_a + dy * cos_a + c[1]))
    return out


# Step 3: Scale to the reference square (non-uniform = classic $1; uniform
# preserves aspect ratio for 1D directional strokes such as swipes/leans).
def scale_to(
    points: Sequence[Point2D],
    size: float = SQUARE_SIZE,
    uniform: bool = False,
) -> List[Point2D]:
    _, _, w, h = bounding_box(points)
    if w < 1e-9 and h < 1e-9:
        return [(0.0, 0.0) for _ in points]
    if uniform:
        scale = size / max(w, h, 1e-9)
        return [(x * scale, y * scale) for x, y in points]
    sx = size / max(w, 1e-9) if w > 1e-6 else 1.0
    sy = size / max(h, 1e-9) if h > 1e-6 else 1.0
    return [(x * sx, y * sy) for x, y in points]


# Step 4: Translate centroid to origin (0, 0).
def translate_to(points: Sequence[Point2D], origin: Point2D = ORIGIN) -> List[Point2D]:
    c = centroid(points)
    ox, oy = origin
    return [(x + ox - c[0], y + oy - c[1]) for x, y in points]


def normalize(
    points: Sequence[Point2D],
    n: int = NUM_POINTS,
    size: float = SQUARE_SIZE,
    rotation_invariant: bool = True,
    uniform_scale: bool = False,
) -> List[Point2D]:
    """Run Steps 1-4 of the $1 normalization pipeline."""
    pts = resample(points, n)
    if rotation_invariant:
        pts = rotate_by(pts, -indicative_angle(pts))
    pts = scale_to(pts, size, uniform=uniform_scale)
    pts = translate_to(pts, ORIGIN)
    return pts


# Step 5: Match via Golden Section Search (GSS).
def path_distance(pts1: Sequence[Point2D], pts2: Sequence[Point2D]) -> float:
    count = min(len(pts1), len(pts2))
    if count == 0:
        return float("inf")
    return sum(distance(pts1[i], pts2[i]) for i in range(count)) / count


def distance_at_angle(
    points: Sequence[Point2D],
    template_points: Sequence[Point2D],
    radians: float,
) -> float:
    return path_distance(rotate_by(points, radians), template_points)


def distance_at_best_angle(
    points: Sequence[Point2D],
    template_points: Sequence[Point2D],
    angle_a: float = -ANGLE_RANGE,
    angle_b: float = ANGLE_RANGE,
    threshold: float = ANGLE_PRECISION,
) -> float:
    a, b = angle_a, angle_b
    x1 = PHI * a + (1.0 - PHI) * b
    f1 = distance_at_angle(points, template_points, x1)
    x2 = (1.0 - PHI) * a + PHI * b
    f2 = distance_at_angle(points, template_points, x2)
    while abs(b - a) > threshold:
        if f1 < f2:
            b = x2
            x2 = x1
            f2 = f1
            x1 = PHI * a + (1.0 - PHI) * b
            f1 = distance_at_angle(points, template_points, x1)
        else:
            a = x1
            x1 = x2
            f1 = f2
            x2 = (1.0 - PHI) * a + PHI * b
            f2 = distance_at_angle(points, template_points, x2)
    return min(f1, f2)


def distance_to_score(best_distance: float, size: float = SQUARE_SIZE) -> float:
    """Convert average point distance to Wobbrock et al.'s [0, 1] score."""
    half_diag = 0.5 * math.sqrt(2.0 * size * size)
    return max(0.0, min(1.0, 1.0 - best_distance / half_diag))


# ---------------------------------------------------------------------------
# Templates, results, and core recognizer class
# ---------------------------------------------------------------------------
@dataclass
class Dollar1Template:
    name: str
    raw_points: List[Point2D]
    points: List[Point2D]
    rotation_invariant: bool = True
    uniform_scale: bool = False
    source: str = "unknown"
    stream: str = "default"
    metadata: Dict[str, object] = field(default_factory=dict)


@dataclass
class ActionResult:
    """Structured output returned by every $1 recognition attempt."""

    action: Optional[str]
    score: float
    best_distance: float
    threshold: float
    accepted: bool
    source: str                     # "skeleton" | "object" | "generic"
    stream: str                     # landmark name or "object"
    raw_points: int
    resampled_points: int
    path_length: float
    duration: float
    all_scores: Dict[str, float] = field(default_factory=dict)
    track_id: Optional[object] = None
    object_label: Optional[str] = None
    rotation_invariant: bool = True
    uniform_scale: bool = False
    timestamp: float = field(default_factory=time.time)
    reject_reason: Optional[str] = None

    def to_hub_message(self) -> dict:
        """Wire message emitted to the AYATLA hub (type='action')."""
        return {
            "type": "action",
            "recognizer": "dollar1",
            "source": self.source,
            "name": self.action,
            "score": round(self.score, 4),
            "distance": round(self.best_distance, 3),
            "threshold": round(self.threshold, 4),
            "accepted": self.accepted,
            "landmark": self.stream if self.source == "skeleton" else None,
            "track_id": self.track_id,
            "object_label": self.object_label,
            "raw_points": self.raw_points,
            "resampled_points": self.resampled_points,
            "path_length": round(self.path_length, 4),
            "duration": round(self.duration, 3),
            "timestamp": round(self.timestamp, 3),
        }


class Dollar1Recognizer:
    """Configurable $1 Unistroke Recognizer supporting template matching."""

    def __init__(
        self,
        templates: Optional[Iterable[Dollar1Template]] = None,
        n_points: int = NUM_POINTS,
        square_size: float = SQUARE_SIZE,
        rotation_invariant: bool = True,
        uniform_scale: bool = False,
        angle_range: Optional[float] = None,
        angle_precision: float = ANGLE_PRECISION,
        score_threshold: float = DEFAULT_SCORE_THRESHOLD,
        source: str = "generic",
    ):
        self.n_points = int(n_points)
        self.square_size = float(square_size)
        self.rotation_invariant = bool(rotation_invariant)
        self.uniform_scale = bool(uniform_scale)
        if angle_range is None:
            self.angle_range = ANGLE_RANGE if self.rotation_invariant else DIRECTIONAL_ANGLE_RANGE
        else:
            self.angle_range = float(angle_range)
        self.angle_precision = float(angle_precision)
        self.score_threshold = float(score_threshold)
        self.source = source
        self.templates: List[Dollar1Template] = []
        if templates:
            for t in templates:
                self.templates.append(t)

    def add_template(
        self,
        name: str,
        raw_points: Sequence[Point2D],
        source: str = "recorded",
        stream: str = "default",
        rotation_invariant: Optional[bool] = None,
        uniform_scale: Optional[bool] = None,
        metadata: Optional[Dict[str, object]] = None,
    ) -> Dollar1Template:
        rot = self.rotation_invariant if rotation_invariant is None else bool(rotation_invariant)
        uni = self.uniform_scale if uniform_scale is None else bool(uniform_scale)
        pts = [(float(p[0]), float(p[1])) for p in raw_points]
        norm = normalize(pts, self.n_points, self.square_size, rot, uni)
        tmpl = Dollar1Template(
            name=name,
            raw_points=pts,
            points=norm,
            rotation_invariant=rot,
            uniform_scale=uni,
            source=source,
            stream=stream,
            metadata=dict(metadata or {}),
        )
        self.templates.append(tmpl)
        return tmpl

    def class_names(self) -> List[str]:
        return sorted({t.name for t in self.templates})

    def recognize(
        self,
        raw_points: Sequence[Point2D],
        duration: float = 0.0,
        stream: str = "default",
        threshold: Optional[float] = None,
        track_id: Optional[object] = None,
        object_label: Optional[str] = None,
        allowed_names: Optional[Sequence[str]] = None,
        timestamp: Optional[float] = None,
        exclude_template: Optional[Dollar1Template] = None,
        angle_range_override: Optional[float] = None,
    ) -> ActionResult:
        """Run full $1 recognition on a 2D unistroke trajectory."""
        pts = [(float(p[0]), float(p[1])) for p in raw_points]
        thresh = self.score_threshold if threshold is None else float(threshold)
        ts = time.time() if timestamp is None else float(timestamp)
        plen = path_length(pts)

        if not self.templates:
            return ActionResult(
                action=None, score=0.0, best_distance=float("inf"), threshold=thresh,
                accepted=False, source=self.source, stream=stream,
                raw_points=len(pts), resampled_points=0, path_length=plen,
                duration=duration, track_id=track_id, object_label=object_label,
                rotation_invariant=self.rotation_invariant, uniform_scale=self.uniform_scale,
                timestamp=ts, reject_reason="no templates loaded",
            )
        if len(pts) < 2 or plen < 1e-6:
            return ActionResult(
                action=None, score=0.0, best_distance=float("inf"), threshold=thresh,
                accepted=False, source=self.source, stream=stream,
                raw_points=len(pts), resampled_points=0, path_length=plen,
                duration=duration, track_id=track_id, object_label=object_label,
                rotation_invariant=self.rotation_invariant, uniform_scale=self.uniform_scale,
                timestamp=ts, reject_reason="trajectory too short",
            )

        candidate = normalize(
            pts,
            n=self.n_points,
            size=self.square_size,
            rotation_invariant=self.rotation_invariant,
            uniform_scale=self.uniform_scale,
        )
        ang_range = self.angle_range if angle_range_override is None else float(angle_range_override)
        allowed = set(allowed_names) if allowed_names is not None else None

        best_name: Optional[str] = None
        best_dist = float("inf")
        best_per_class: Dict[str, float] = {}

        for tmpl in self.templates:
            if tmpl is exclude_template:
                continue
            if allowed is not None and tmpl.name not in allowed:
                continue
            if tmpl.stream != "default" and stream != "default" and tmpl.stream != stream:
                continue
            d = distance_at_best_angle(
                candidate,
                tmpl.points,
                -ang_range,
                ang_range,
                self.angle_precision,
            )
            sc = distance_to_score(d, self.square_size)
            prev = best_per_class.get(tmpl.name)
            if prev is None or sc > prev:
                best_per_class[tmpl.name] = round(sc, 4)
            if d < best_dist:
                best_dist = d
                best_name = tmpl.name

        if best_name is None:
            return ActionResult(
                action=None, score=0.0, best_distance=float("inf"), threshold=thresh,
                accepted=False, source=self.source, stream=stream,
                raw_points=len(pts), resampled_points=len(candidate), path_length=plen,
                duration=duration, track_id=track_id, object_label=object_label,
                rotation_invariant=self.rotation_invariant, uniform_scale=self.uniform_scale,
                timestamp=ts, reject_reason="no compatible templates",
            )

        score = distance_to_score(best_dist, self.square_size)
        accepted = score >= thresh
        return ActionResult(
            action=best_name,
            score=score,
            best_distance=best_dist,
            threshold=thresh,
            accepted=accepted,
            source=self.source,
            stream=stream,
            raw_points=len(pts),
            resampled_points=len(candidate),
            path_length=plen,
            duration=duration,
            all_scores=best_per_class,
            track_id=track_id,
            object_label=object_label,
            rotation_invariant=self.rotation_invariant,
            uniform_scale=self.uniform_scale,
            timestamp=ts,
            reject_reason=None if accepted else f"score {score:.3f} < threshold {thresh:.3f}",
        )

    def save_json(self, path: Path, extra_meta: Optional[Dict[str, object]] = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        doc = {
            "recognizer": "dollar1_unistroke_v1",
            "algorithm": "Wobbrock, Wilson, & Li (2007) $1 Unistroke Recognizer",
            "source_kind": self.source,
            "n_points": self.n_points,
            "square_size": self.square_size,
            "rotation_invariant": self.rotation_invariant,
            "uniform_scale": self.uniform_scale,
            "angle_range_deg": round(math.degrees(self.angle_range), 2),
            "score_threshold": self.score_threshold,
            "metadata": dict(extra_meta or {}),
            "templates": [
                {
                    "name": t.name,
                    "stream": t.stream,
                    "source": t.source,
                    "metadata": t.metadata,
                    "points": [[round(x, 4), round(y, 4)] for x, y in t.raw_points],
                }
                for t in self.templates
            ],
        }
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load_json(
        cls,
        path: Path,
        score_threshold: Optional[float] = None,
        rotation_invariant: Optional[bool] = None,
        uniform_scale: Optional[bool] = None,
    ) -> "Dollar1Recognizer":
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        rot = data.get("rotation_invariant", True) if rotation_invariant is None else rotation_invariant
        uni = data.get("uniform_scale", False) if uniform_scale is None else uniform_scale
        thresh = data.get("score_threshold", DEFAULT_SCORE_THRESHOLD) if score_threshold is None else score_threshold
        ang_deg = data.get("angle_range_deg")
        rec = cls(
            n_points=int(data.get("n_points", NUM_POINTS)),
            square_size=float(data.get("square_size", SQUARE_SIZE)),
            rotation_invariant=bool(rot),
            uniform_scale=bool(uni),
            angle_range=math.radians(float(ang_deg)) if ang_deg is not None else None,
            score_threshold=float(thresh),
            source=str(data.get("source_kind", "generic")),
        )
        for entry in data.get("templates", []):
            pts = [(float(p[0]), float(p[1])) for p in entry.get("points", [])]
            if len(pts) < 2:
                continue
            rec.add_template(
                name=str(entry["name"]),
                raw_points=pts,
                source=str(entry.get("source", "loaded")),
                stream=str(entry.get("stream", "default")),
                metadata=entry.get("metadata") or {},
            )
        return rec


# ---------------------------------------------------------------------------
# Trajectory recording helper
# ---------------------------------------------------------------------------
class TrajectoryRecorder:
    """Rolling timestamped 2D trajectory buffer with idle/window helpers."""

    def __init__(self, max_duration: float = 1.6, max_points: int = 120):
        self.max_duration = float(max_duration)
        self.max_points = int(max_points)
        self.samples: Deque[Tuple[float, float, float]] = deque(maxlen=max_points)

    def clear(self) -> None:
        self.samples.clear()

    def append(self, t: float, x: float, y: float) -> None:
        self.samples.append((float(t), float(x), float(y)))
        while self.samples and (t - self.samples[0][0]) > self.max_duration:
            self.samples.popleft()

    def points(self) -> List[Point2D]:
        return [(x, y) for _, x, y in self.samples]

    def duration(self) -> float:
        if len(self.samples) < 2:
            return 0.0
        return max(0.0, self.samples[-1][0] - self.samples[0][0])

    def length(self) -> float:
        return path_length(self.points())

    def span(self) -> Tuple[float, float]:
        if not self.samples:
            return (0.0, 0.0)
        _, _, w, h = bounding_box(self.points())
        return (w, h)

    def net_displacement(self) -> Point2D:
        if len(self.samples) < 2:
            return (0.0, 0.0)
        return (self.samples[-1][1] - self.samples[0][1], self.samples[-1][2] - self.samples[0][2])

    def last_time(self) -> Optional[float]:
        return self.samples[-1][0] if self.samples else None

    def __len__(self) -> int:
        return len(self.samples)


# ---------------------------------------------------------------------------
# PART A: Skeleton-based $1 Action Recognition
# ---------------------------------------------------------------------------
SKELETON_STREAMS = ("nose", "shoulder", "left_wrist", "right_wrist")
SKELETON_STREAM_IDS = {1: "nose", 2: "shoulder", 3: "left_wrist", 4: "right_wrist"}


def extract_stroke_from_template_rows(
    rows: Sequence[Sequence[float]],
    stroke_id: int,
) -> List[Point2D]:
    """Extract a single landmark's 2D trajectory from templates/*.json rows."""
    return [(float(r[0]), float(r[1])) for r in rows if int(r[2]) == stroke_id]


def dominant_skeleton_stream(
    buffers: Dict[str, List[Point2D]],
    min_path: float = SKELETON_MIN_PATH,
) -> Tuple[Optional[str], List[Point2D], float]:
    """Select the active landmark stream with largest path length.

    Wait: jump in AYATLA's real recordings moves both wrists (~3.2 shoulder
    widths) while nose/shoulder stay still (~0.2). Squat and lean move nose &
    shoulders cleanly (1.1-2.0 shoulder widths). Returning the primary stream
    with an explicit priority (head/nose for whole-body moves, else wrist)
    produces clean unistroke trajectories for $1 matching.
    """
    best_name: Optional[str] = None
    best_pts: List[Point2D] = []
    best_len = 0.0
    for name in ("nose", "right_wrist", "left_wrist", "shoulder"):
        pts = buffers.get(name) or []
        if len(pts) < 2:
            continue
        plen = path_length(pts)
        if plen > best_len:
            best_name, best_pts, best_len = name, pts, plen
    if best_len < min_path:
        return None, [], best_len
    return best_name, best_pts, best_len


def extract_skeleton_features_dict(
    upper_body_features: dict,
) -> Dict[str, Optional[Point2D]]:
    """Map vision.UpperBodyFeatures output to named 2D points."""
    return {
        "nose": upper_body_features.get("nose"),
        "shoulder": upper_body_features.get("shoulder"),
        "left_wrist": upper_body_features.get("left_wrist"),
        "right_wrist": upper_body_features.get("right_wrist"),
    }


def extract_skeleton_points_from_landmarks(
    landmarks,
    aspect: float = 16.0 / 9.0,
    min_visibility: float = 0.35,
) -> Optional[Dict[str, Optional[Point2D]]]:
    """Extract shoulder-normalized 2D points directly from MediaPipe pose landmarks.

    Independent of vision.py so dollar1_recognizer.py can be imported without
    requiring MediaPipe during testing or standalone use.
    Indices match MediaPipe PoseLandmark: NOSE=0, LEFT_SHOULDER=11,
    RIGHT_SHOULDER=12, LEFT_WRIST=15, RIGHT_WRIST=16.
    """
    if landmarks is None:
        return None

    def get_xy(idx: int, min_vis: float) -> Optional[Point2D]:
        try:
            lm = landmarks[idx]
            if getattr(lm, "visibility", 1.0) < min_vis:
                return None
            return (float(lm.x) * aspect, float(lm.y))
        except (IndexError, TypeError, AttributeError):
            return None

    nose = get_xy(0, max(0.5, min_visibility))
    ls = get_xy(11, max(0.5, min_visibility))
    rs = get_xy(12, max(0.5, min_visibility))
    if nose is None or ls is None or rs is None:
        return None
    mid = ((ls[0] + rs[0]) * 0.5, (ls[1] + rs[1]) * 0.5)
    width = math.hypot(ls[0] - rs[0], ls[1] - rs[1])
    if width < 0.03:
        return None

    def norm(p: Optional[Point2D]) -> Optional[Point2D]:
        if p is None:
            return None
        return ((p[0] - mid[0]) / width, (p[1] - mid[1]) / width)

    return {
        "nose": norm(nose),
        "shoulder": (0.0, 0.0),
        "left_wrist": norm(get_xy(15, min_visibility)),
        "right_wrist": norm(get_xy(16, min_visibility)),
    }


def _select_skeleton_stroke(
    buffers: Dict[str, List[Point2D]],
    min_path: float = SKELETON_MIN_PATH,
) -> Tuple[Optional[str], List[Point2D], float]:
    """Choose the best unistroke landmark trajectory for skeleton classification.

    - If head/nose displacement is significant (>= 0.8 shoulder widths), use
      the `nose` stroke — ideal for whole-body actions (squat, lean_left, lean_right).
    - Otherwise, if a wrist moves significantly (e.g. arms-up jump or wave), use
      the most active wrist stroke.
    """
    nose_pts = buffers.get("nose") or []
    nose_len = path_length(nose_pts) if len(nose_pts) >= 2 else 0.0
    if nose_len >= 0.8 and len(nose_pts) >= SKELETON_MIN_POINTS:
        return "nose", nose_pts, nose_len

    best_wrist, best_pts, best_len = None, [], 0.0
    for wname in ("right_wrist", "left_wrist"):
        pts = buffers.get(wname) or []
        if len(pts) >= SKELETON_MIN_POINTS:
            plen = path_length(pts)
            if plen > best_len:
                best_wrist, best_pts, best_len = wname, pts, plen
    if best_wrist and best_len >= min_path:
        return best_wrist, best_pts, best_len

    if nose_len >= min_path and len(nose_pts) >= SKELETON_MIN_POINTS:
        return "nose", nose_pts, nose_len
    return None, [], max(nose_len, best_len)


def build_skeleton_templates_from_legacy_dir(
    legacy_dir: Path,
    gestures: Sequence[str] = ("jump", "squat", "lean_left", "lean_right"),
) -> Dollar1Recognizer:
    """Derive real $1 unistroke skeleton templates from AYATLA's existing
    recorded MediaPipe Pose samples (templates/*.json).

    Each action uses its physically active landmark stroke:
      - jump       -> right_wrist (stroke_id=4) and left_wrist (stroke_id=3)
      - squat      -> nose (stroke_id=1)
      - lean_left  -> nose (stroke_id=1)
      - lean_right -> nose (stroke_id=1)
    """
    rec = Dollar1Recognizer(
        n_points=NUM_POINTS,
        square_size=SQUARE_SIZE,
        rotation_invariant=False,   # direction distinguishes jump/squat/lean_left/lean_right
        uniform_scale=True,         # preserve aspect ratio for straight directional paths
        angle_range=DIRECTIONAL_ANGLE_RANGE,
        score_threshold=0.75,
        source="skeleton",
    )
    stream_map = {
        "jump": [(4, "right_wrist"), (3, "left_wrist")],
        "squat": [(1, "nose")],
        "lean_left": [(1, "nose")],
        "lean_right": [(1, "nose")],
    }
    legacy_dir = Path(legacy_dir)
    for gesture in gestures:
        path = legacy_dir / f"{gesture}.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        for sample_idx, rows in enumerate(data.get("samples", [])):
            for sid, sname in stream_map.get(gesture, [(1, "nose")]):
                pts = extract_stroke_from_template_rows(rows, sid)
                if len(pts) >= 4 and path_length(pts) >= SKELETON_MIN_PATH:
                    rec.add_template(
                        name=gesture,
                        raw_points=pts,
                        source="recorded_mediapipe_pose",
                        stream=sname,
                        metadata={
                            "origin_file": path.name,
                            "sample_index": sample_idx,
                            "stroke_id": sid,
                            "landmark": sname,
                        },
                    )
    return rec


class SkeletonActionRecognizer:
    """Real-time $1 unistroke skeleton action recognizer.

    Runs safely alongside AYATLA's existing vision detectors: consumes the same
    shoulder-normalized upper-body features without running MediaPipe again.
    """

    def __init__(
        self,
        recognizer: Optional[Dollar1Recognizer] = None,
        template_path: Optional[Path] = None,
        max_duration: float = 1.1,
        classify_interval: float = 0.15,
        min_points: int = SKELETON_MIN_POINTS,
        min_path: float = SKELETON_MIN_PATH,
        cooldown: float = 0.85,
        score_threshold: Optional[float] = None,
    ):
        if recognizer is not None:
            self.recognizer = recognizer
        elif template_path is not None and Path(template_path).exists():
            self.recognizer = Dollar1Recognizer.load_json(
                Path(template_path), score_threshold=score_threshold
            )
        else:
            self.recognizer = Dollar1Recognizer(
                rotation_invariant=False,
                uniform_scale=True,
                angle_range=DIRECTIONAL_ANGLE_RANGE,
                score_threshold=0.75 if score_threshold is None else score_threshold,
                source="skeleton",
            )
        self.buffers: Dict[str, TrajectoryRecorder] = {
            s: TrajectoryRecorder(max_duration=max_duration) for s in SKELETON_STREAMS
        }
        self.classify_interval = float(classify_interval)
        self.min_points = int(min_points)
        self.min_path = float(min_path)
        self.cooldown = float(cooldown)
        self.last_classify = 0.0
        self.last_sent: Dict[str, float] = {}
        self.status = "idle"
        self.last_result: Optional[ActionResult] = None

    def reset(self) -> None:
        for buf in self.buffers.values():
            buf.clear()
        self.status = "idle"

    def update(
        self,
        features: Optional[dict],
        now: float,
        threshold: Optional[float] = None,
    ) -> Optional[ActionResult]:
        """Update rolling buffers with one frame of upper-body features.

        Returns an accepted ActionResult when a skeletal action matches above
        threshold (respecting cooldown), else None.
        """
        if features is None:
            self.reset()
            return None

        pts_map = extract_skeleton_features_dict(features)
        for name, pt in pts_map.items():
            if pt is not None:
                self.buffers[name].append(now, pt[0], pt[1])

        if now - self.last_classify < self.classify_interval:
            return None
        self.last_classify = now

        if not self.recognizer.templates:
            self.status = "$1 skeleton: no templates"
            return None

        raw_map = {name: buf.points() for name, buf in self.buffers.items()}
        stream, stroke_pts, plen = _select_skeleton_stroke(raw_map, self.min_path)
        if stream is None or len(stroke_pts) < self.min_points:
            self.status = f"$1 skeleton: still (len={plen:.2f})"
            return None

        # Match only against templates recorded for this landmark stream
        # (e.g. jump on wrists, squat/lean on nose) so cross-landmark shapes
        # cannot interfere.
        duration = self.buffers[stream].duration()
        result = self.recognizer.recognize(
            stroke_pts,
            duration=duration,
            stream=stream,
            threshold=threshold,
            timestamp=now,
        )
        self.last_result = result
        if result.action is None:
            self.status = f"$1 skeleton ({stream}): {result.reject_reason or 'no match'}"
            return None

        self.status = (
            f"$1 skeleton [{stream}]: {result.action} "
            f"{result.score:.2f} (need {result.threshold:.2f})"
        )
        if not result.accepted:
            return None
        if now - self.last_sent.get(result.action, -1e9) < self.cooldown:
            return None
        self.last_sent[result.action] = now
        self.reset()  # one completed movement = one action
        return result


# ---------------------------------------------------------------------------
# PART B: Object-based $1 Action Recognition (consumes Anas's YOLO tracks)
# ---------------------------------------------------------------------------
def parse_object_track_message(msg: dict) -> List[dict]:
    """Normalize an incoming `object_track` message into a list of track dicts.

    Supports both single-object messages:
        {"type":"object_track","track_id":7,"label":"bottle","x":0.4,"y":0.3,...}
    and batched per-frame messages:
        {"type":"object_track","frame_width":1280,"frame_height":720,
         "tracks":[{"track_id":7,"label":"bottle","bbox":[x1,y1,x2,y2],...}]}

    Coordinates are normalized to [0..1] whenever pixel coordinates are sent
    with frame_width/frame_height (or inferred > 1.5 with defaults).
    """
    if not isinstance(msg, dict) or msg.get("type") != "object_track":
        return []
    frame_w = msg.get("frame_width")
    frame_h = msg.get("frame_height")
    default_space = msg.get("coord_space", "normalized")
    default_ts = msg.get("timestamp")

    raw_items = msg["tracks"] if isinstance(msg.get("tracks"), list) else [msg]
    parsed: List[dict] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        track_id = item.get("track_id", item.get("id"))
        if track_id is None:
            continue
        label = str(item.get("label", item.get("class", item.get("cls", "object"))))
        conf = float(item.get("confidence", item.get("conf", 1.0)))
        ts = float(item.get("timestamp", default_ts if default_ts is not None else time.time()))
        x, y = item.get("x"), item.get("y")
        bbox = item.get("bbox")
        if (x is None or y is None) and isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            x1, y1, x2, y2 = (float(v) for v in bbox)
            x, y = (x1 + x2) * 0.5, (y1 + y2) * 0.5
        if x is None or y is None:
            continue
        x, y = float(x), float(y)
        fw = float(item.get("frame_width", frame_w) or 0.0)
        fh = float(item.get("frame_height", frame_h) or 0.0)
        space = item.get("coord_space", default_space)
        if space == "pixel" or (fw > 0 and fh > 0 and (abs(x) > 1.5 or abs(y) > 1.5)):
            if fw <= 0 or fh <= 0:
                continue  # cannot safely normalize pixel coords without frame size
            x /= fw
            y /= fh
        parsed.append({
            "track_id": track_id,
            "label": label,
            "x": x,
            "y": y,
            "confidence": conf,
            "timestamp": ts,
            "coord_space": "normalized",
        })
    return parsed


class ObjectTrajectoryTracker:
    """Tracks multiple physical objects by track_id and classifies their
    movement trajectories using the $1 Unistroke Recognizer.

    Crucially, classification depends ONLY on the object's (x, y) movement
    pattern — never on the YOLO class label. The label is preserved as metadata
    so downstream consumers (game / HUD / logs) know which object moved.
    """

    def __init__(
        self,
        recognizer: Optional[Dollar1Recognizer] = None,
        template_path: Optional[Path] = None,
        max_duration: float = 2.5,
        min_points: int = OBJECT_MIN_POINTS,
        min_path: float = OBJECT_MIN_PATH_NORM,
        idle_seconds: float = OBJECT_IDLE_SECONDS,
        stale_seconds: float = OBJECT_STALE_SECONDS,
        cooldown: float = OBJECT_COOLDOWN_SECONDS,
        move_epsilon: float = 0.008,
        min_confidence: float = 0.35,
        score_threshold: Optional[float] = None,
    ):
        if recognizer is not None:
            self.recognizer = recognizer
        elif template_path is not None and Path(template_path).exists():
            self.recognizer = Dollar1Recognizer.load_json(
                Path(template_path), score_threshold=score_threshold
            )
        else:
            self.recognizer = Dollar1Recognizer(
                rotation_invariant=False,
                uniform_scale=True,
                angle_range=DIRECTIONAL_ANGLE_RANGE,
                score_threshold=0.72 if score_threshold is None else score_threshold,
                source="object",
            )
        self.min_points = int(min_points)
        self.min_path = float(min_path)
        self.idle_seconds = float(idle_seconds)
        self.stale_seconds = float(stale_seconds)
        self.cooldown = float(cooldown)
        self.move_epsilon = float(move_epsilon)
        self.min_confidence = float(min_confidence)
        self.max_duration = float(max_duration)

        # track_id -> {"rec": TrajectoryRecorder, "label": str, "last_move": float, "last_seen": float}
        self.tracks: Dict[object, dict] = {}
        self.last_fired: Dict[Tuple[object, str], float] = {}
        self.last_result: Optional[ActionResult] = None

    def ingest_message(self, msg: dict) -> List[ActionResult]:
        """Parse an `object_track` message and feed all detections."""
        results: List[ActionResult] = []
        for det in parse_object_track_message(msg):
            res = self.update(
                track_id=det["track_id"],
                x=det["x"],
                y=det["y"],
                label=det["label"],
                timestamp=det["timestamp"],
                confidence=det["confidence"],
            )
            if res is not None:
                results.append(res)
        return results

    def update(
        self,
        track_id: object,
        x: float,
        y: float,
        label: str = "object",
        timestamp: Optional[float] = None,
        confidence: float = 1.0,
    ) -> Optional[ActionResult]:
        """Record one tracked position sample for `track_id`.

        Triggers $1 classification when the object stops moving briefly after
        drawing a meaningful trajectory (idle segmentation).
        """
        if confidence < self.min_confidence:
            return None
        now = time.time() if timestamp is None else float(timestamp)
        entry = self.tracks.get(track_id)
        if entry is None:
            entry = {
                "rec": TrajectoryRecorder(max_duration=self.max_duration, max_points=180),
                "label": label,
                "last_move": now,
                "last_seen": now,
            }
            self.tracks[track_id] = entry

        entry["label"] = label
        entry["last_seen"] = now
        rec: TrajectoryRecorder = entry["rec"]
        moved = True
        if rec.samples:
            _, px, py = rec.samples[-1]
            moved = distance((px, py), (x, y)) >= self.move_epsilon

        if moved:
            rec.append(now, x, y)
            entry["last_move"] = now
            return None

        # Object paused: if it completed a trajectory, classify it now.
        if (now - entry["last_move"]) >= self.idle_seconds:
            return self.flush_track(track_id, now=now)
        return None

    def flush_track(self, track_id: object, now: Optional[float] = None) -> Optional[ActionResult]:
        """Force classification of a track's accumulated trajectory and clear it."""
        entry = self.tracks.get(track_id)
        if entry is None:
            return None
        rec: TrajectoryRecorder = entry["rec"]
        if len(rec) < self.min_points or rec.length() < self.min_path:
            rec.clear()
            return None
        pts = rec.points()
        dur = rec.duration()
        label = entry["label"]
        ts = time.time() if now is None else float(now)
        rec.clear()

        result = self.recognizer.recognize(
            pts,
            duration=dur,
            stream="object",
            track_id=track_id,
            object_label=label,
            timestamp=ts,
        )
        self.last_result = result
        if not result.accepted or result.action is None:
            return result
        key = (track_id, result.action)
        if ts - self.last_fired.get(key, -1e9) < self.cooldown:
            return None
        self.last_fired[key] = ts
        return result

    def flush_stale(self, now: Optional[float] = None) -> List[ActionResult]:
        """Classify and drop tracks unseen for >= stale_seconds."""
        ts = time.time() if now is None else float(now)
        results: List[ActionResult] = []
        for tid in list(self.tracks.keys()):
            entry = self.tracks[tid]
            if (ts - entry["last_seen"]) >= self.stale_seconds:
                res = self.flush_track(tid, now=ts)
                if res is not None:
                    results.append(res)
                self.tracks.pop(tid, None)
        return results

    def active_trajectory(self, track_id: object) -> List[Point2D]:
        entry = self.tracks.get(track_id)
        return entry["rec"].points() if entry else []


# ---------------------------------------------------------------------------
# Canonical geometric trajectory generators (used to seed object templates)
# ---------------------------------------------------------------------------
def _line_stroke(p0: Point2D, p1: Point2D, n: int = 32) -> List[Point2D]:
    return [
        (p0[0] + (p1[0] - p0[0]) * i / (n - 1), p0[1] + (p1[1] - p0[1]) * i / (n - 1))
        for i in range(n)
    ]


def _circle_stroke(clockwise: bool = True, n: int = 48, start_deg: float = -90.0) -> List[Point2D]:
    pts: List[Point2D] = []
    # Image coordinates: y grows downward, so increasing angle is clockwise.
    step = 360.0 if clockwise else -360.0
    for i in range(n):
        a = math.radians(start_deg + step * i / (n - 1))
        pts.append((0.5 + 0.22 * math.cos(a), 0.5 + 0.22 * math.sin(a)))
    return pts


def _zigzag_stroke() -> List[Point2D]:
    pts: List[Point2D] = []
    pts.extend(_line_stroke((0.25, 0.30), (0.75, 0.30), 16))
    pts.extend(_line_stroke((0.75, 0.30), (0.25, 0.70), 20)[1:])
    pts.extend(_line_stroke((0.25, 0.70), (0.75, 0.70), 16)[1:])
    return pts


def _check_stroke() -> List[Point2D]:
    pts: List[Point2D] = []
    pts.extend(_line_stroke((0.25, 0.52), (0.44, 0.72), 14))
    pts.extend(_line_stroke((0.44, 0.72), (0.78, 0.28), 22)[1:])
    return pts


def build_default_object_recognizer() -> Dollar1Recognizer:
    """Create canonical $1 object-motion templates for AYATLA.

    All coordinates lie in normalized [0..1] image space (y grows downward):
      - obj_swipe_left  : quick left sweep   (dodge / menu previous)
      - obj_swipe_right : quick right sweep  (dodge / menu next)
      - obj_swipe_up    : upward lift        (jump / boost)
      - obj_swipe_down  : downward drop      (slide / duck)
      - obj_circle_cw   : clockwise circle   (activate Shield power-up)
      - obj_circle_ccw  : CCW circle         (activate Magnet power-up)
      - obj_zigzag      : Z-shape lightning  (activate 2x Score power-up)
      - obj_check       : checkmark          (confirm / trigger power-up)
    """
    rec = Dollar1Recognizer(
        n_points=NUM_POINTS,
        square_size=SQUARE_SIZE,
        rotation_invariant=False,   # preserve swipe direction & circle chirality
        uniform_scale=True,         # preserve aspect ratio for straight swipes
        angle_range=DIRECTIONAL_ANGLE_RANGE,
        score_threshold=0.72,
        source="object",
    )
    canonical = {
        "obj_swipe_left": (_line_stroke((0.75, 0.50), (0.25, 0.50)), "Dodge / step left"),
        "obj_swipe_right": (_line_stroke((0.25, 0.50), (0.75, 0.50)), "Dodge / step right"),
        "obj_swipe_up": (_line_stroke((0.50, 0.75), (0.50, 0.25)), "Jump / boost"),
        "obj_swipe_down": (_line_stroke((0.50, 0.25), (0.50, 0.75)), "Slide / duck"),
        "obj_circle_cw": (_circle_stroke(clockwise=True), "Activate Shield power-up"),
        "obj_circle_ccw": (_circle_stroke(clockwise=False), "Activate Magnet power-up"),
        "obj_zigzag": (_zigzag_stroke(), "Activate 2x Score power-up"),
        "obj_check": (_check_stroke(), "Confirm / activate stored power-up"),
    }
    for name, (pts, meaning) in canonical.items():
        rec.add_template(
            name=name,
            raw_points=pts,
            source="canonical_reference",
            stream="object",
            metadata={"meaning": meaning},
        )
    return rec


def generate_default_templates(template_dir: Path) -> Tuple[Path, Path]:
    """Write dollar1_skeleton.json and dollar1_object.json into `template_dir`."""
    template_dir = Path(template_dir)
    skel_rec = build_skeleton_templates_from_legacy_dir(template_dir)
    skel_path = template_dir / "dollar1_skeleton.json"
    skel_rec.save_json(
        skel_path,
        extra_meta={
            "note": (
                "Derived from real AYATLA MediaPipe Pose recordings in "
                "templates/{jump,squat,lean_left,lean_right}.json. "
                "Orientation-preserving with uniform scaling."
            ),
            "stream_mapping": {
                "jump": ["right_wrist", "left_wrist"],
                "squat": ["nose"],
                "lean_left": ["nose"],
                "lean_right": ["nose"],
            },
        },
    )
    obj_rec = build_default_object_recognizer()
    obj_path = template_dir / "dollar1_object.json"
    obj_rec.save_json(
        obj_path,
        extra_meta={
            "note": (
                "Canonical reference object movement trajectories in normalized "
                "[0..1] image coordinates (y down). Replace or augment with real "
                "YOLO-tracked samples recorded via action_recognizer.py --mode record-object."
            ),
        },
    )
    return skel_path, obj_path


if __name__ == "__main__":
    here = Path(__file__).resolve().parent / "templates"
    s_path, o_path = generate_default_templates(here)
    print(f"Generated: {s_path}")
    print(f"Generated: {o_path}")

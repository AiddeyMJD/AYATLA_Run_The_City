"""
YOLO26n object detection + ByteTrack multi-object tracking for AYATLA.

Runs on frames already captured by vision.py (no second webcam).
Produces per-object track IDs, class labels, confidence, bounding boxes,
centroids and short movement trajectories for hub consumers (Youssef $1,
Lydia AR coordinates).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# COCO class ids relevant to AYATLA (player + handheld / prop objects).
AYATLA_CLASS_IDS = frozenset({
    0,   # person
    32,  # sports ball
    39,  # bottle
    41,  # cup
    64,  # mouse
    65,  # remote
    66,  # keyboard
    67,  # cell phone
    73,  # book
})

DEFAULT_MODEL = "yolo26n.pt"
# Prefer YOLO26n; fall back if an older ultralytics build cannot fetch it.
MODEL_FALLBACKS = ("yolo26n.pt", "yolo11n.pt", "yolov8n.pt")
DEFAULT_CONF = 0.35
DEFAULT_IMGSZ = 480
DEFAULT_TRAJECTORY_LEN = 32
POWERUP_ROI_FRAC = 0.42
POWERUP_HOLD_SECONDS = 0.5


@dataclass
class TrackedObject:
    track_id: int
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: Tuple[float, float, float, float]
    centroid: Tuple[float, float]
    trajectory: List[Tuple[float, float]] = field(default_factory=list)
    age_frames: int = 1

    def to_dict(self, image_w: int, image_h: int) -> dict:
        x1, y1, x2, y2 = self.bbox_xyxy
        cx, cy = self.centroid
        w = max(float(image_w), 1.0)
        h = max(float(image_h), 1.0)
        return {
            "track_id": int(self.track_id),
            "class_id": int(self.class_id),
            "class_name": self.class_name,
            "confidence": round(float(self.confidence), 4),
            "bbox_xyxy": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
            "centroid": [round(cx, 1), round(cy, 1)],
            "cx_norm": round(cx / w, 4),
            "cy_norm": round(cy / h, 4),
            "bbox_norm": [
                round(x1 / w, 4), round(y1 / h, 4),
                round(x2 / w, 4), round(y2 / h, 4),
            ],
            "trajectory": [[round(px, 1), round(py, 1)] for px, py in self.trajectory],
            "trajectory_norm": [
                [round(px / w, 4), round(py / h, 4)] for px, py in self.trajectory
            ],
            "age_frames": int(self.age_frames),
        }


class YoloTracker:
    """Ultralytics YOLO26n + ByteTrack wrapper with trajectory history."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        conf: float = DEFAULT_CONF,
        imgsz: int = DEFAULT_IMGSZ,
        trajectory_len: int = DEFAULT_TRAJECTORY_LEN,
        class_ids: Optional[Sequence[int]] = None,
    ):
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "ultralytics is required for YOLO tracking. "
                "Install with: pip install ultralytics"
            ) from exc

        self.model_name, self.model = self._load_model(YOLO, model_name)
        self.conf = float(conf)
        self.imgsz = int(imgsz)
        self.class_ids = list(class_ids) if class_ids is not None else sorted(AYATLA_CLASS_IDS)
        self.trajectory_len = max(2, int(trajectory_len))
        self._histories: Dict[int, Deque[Tuple[float, float]]] = {}
        self._ages: Dict[int, int] = {}
        self._powerup_started: Optional[float] = None
        self._powerup_sent = False
        self.frame_id = 0
        self.last_objects: List[TrackedObject] = []
        names = getattr(self.model, "names", None) or {}
        self.class_names = {int(k): str(v) for k, v in names.items()} if isinstance(names, dict) else {}

    @staticmethod
    def _load_model(yolo_cls, model_name: str):
        candidates = [model_name] + [m for m in MODEL_FALLBACKS if m != model_name]
        errors = []
        for name in candidates:
            try:
                model = yolo_cls(name)
                if name != model_name:
                    print(f"[yolo] requested {model_name} unavailable; using {name}")
                return name, model
            except Exception as exc:  # network / missing weight / unsupported name
                errors.append(f"{name}: {exc}")
        raise RuntimeError(
            "Could not load any YOLO weights. Tried: "
            + "; ".join(errors)
        )

    def reset(self) -> None:
        self._histories.clear()
        self._ages.clear()
        self._powerup_started = None
        self._powerup_sent = False
        self.last_objects = []

    def update(self, frame: np.ndarray, now: float) -> List[TrackedObject]:
        """Run detection+tracking on one BGR frame. Returns active tracks."""
        self.frame_id += 1
        h, w = frame.shape[:2]
        results = self.model.track(
            source=frame,
            persist=True,
            conf=self.conf,
            imgsz=self.imgsz,
            classes=self.class_ids,
            tracker="bytetrack.yaml",
            verbose=False,
        )
        objects: List[TrackedObject] = []
        seen_ids = set()

        if results:
            result = results[0]
            boxes = getattr(result, "boxes", None)
            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                clss = boxes.cls.cpu().numpy().astype(int)
                if boxes.id is not None:
                    ids = boxes.id.cpu().numpy().astype(int)
                else:
                    # Detection-only fallback if tracker IDs are unavailable this frame.
                    ids = np.arange(len(xyxy)) + 1

                for i in range(len(xyxy)):
                    track_id = int(ids[i])
                    class_id = int(clss[i])
                    x1, y1, x2, y2 = [float(v) for v in xyxy[i]]
                    cx = 0.5 * (x1 + x2)
                    cy = 0.5 * (y1 + y2)
                    hist = self._histories.setdefault(
                        track_id, deque(maxlen=self.trajectory_len)
                    )
                    hist.append((cx, cy))
                    self._ages[track_id] = self._ages.get(track_id, 0) + 1
                    seen_ids.add(track_id)
                    class_name = self.class_names.get(class_id, str(class_id))
                    objects.append(
                        TrackedObject(
                            track_id=track_id,
                            class_id=class_id,
                            class_name=class_name,
                            confidence=float(confs[i]),
                            bbox_xyxy=(x1, y1, x2, y2),
                            centroid=(cx, cy),
                            trajectory=list(hist),
                            age_frames=self._ages[track_id],
                        )
                    )

        for tid in list(self._histories.keys()):
            if tid not in seen_ids:
                self._histories.pop(tid, None)
                self._ages.pop(tid, None)

        self.last_objects = objects
        return objects

    def powerup_gesture(self, objects: Sequence[TrackedObject], frame_h: int, now: float) -> Optional[str]:
        """Emit object_power_up when a non-person track stays in the upper ROI."""
        roi_y = frame_h * POWERUP_ROI_FRAC
        visible = any(
            obj.class_name != "person" and obj.centroid[1] <= roi_y
            for obj in objects
        )
        if visible:
            if self._powerup_started is None:
                self._powerup_started = now
            if not self._powerup_sent and now - self._powerup_started >= POWERUP_HOLD_SECONDS:
                self._powerup_sent = True
                return "object_power_up"
        else:
            self._powerup_started = None
            self._powerup_sent = False
        return None

    def to_hub_message(self, objects: Sequence[TrackedObject], image_w: int, image_h: int,
                       timestamp: float) -> dict:
        return {
            "type": "objects",
            "frame_id": int(self.frame_id),
            "timestamp": float(timestamp),
            "image_size": {"w": int(image_w), "h": int(image_h)},
            "objects": [obj.to_dict(image_w, image_h) for obj in objects],
        }

    def draw(self, frame: np.ndarray, objects: Optional[Sequence[TrackedObject]] = None) -> None:
        """Overlay boxes, labels and trajectory polylines on the debug frame."""
        objs = list(objects if objects is not None else self.last_objects)
        for obj in objs:
            x1, y1, x2, y2 = [int(v) for v in obj.bbox_xyxy]
            color = (40, 200, 255) if obj.class_name == "person" else (80, 220, 120)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label = f"ID {obj.track_id}:{obj.class_name} {obj.confidence:.2f}"
            ty = max(18, y1 - 8)
            cv2.putText(frame, label, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
            if len(obj.trajectory) >= 2:
                pts = np.array([[int(p[0]), int(p[1])] for p in obj.trajectory], dtype=np.int32)
                cv2.polylines(frame, [pts], isClosed=False, color=color, thickness=2)
            cx, cy = int(obj.centroid[0]), int(obj.centroid[1])
            cv2.circle(frame, (cx, cy), 4, color, -1)

#!/usr/bin/env python3
"""
action_recognizer.py - AYATLA Phase IV $1 Action Recognition service & demo tool.

Modes
-----
  python action_recognizer.py --mode hub
      Connects to the AYATLA hub (role="action_recognizer"), receives
      `object_track` coordinate messages (or vision.py's per-frame YOLO
      `objects` messages, converted automatically), classifies
      each tracked object's movement trajectory using the $1 Unistroke
      Recognizer, and publishes `action` messages back to the hub.

  python action_recognizer.py --mode demo-skeleton
      Demonstrates Part A (skeleton-based $1 recognition) on the real recorded
      MediaPipe Pose templates in templates/{jump,squat,lean_left,lean_right}.json:
      prints a step-by-step pipeline trace (raw -> extracted -> resampled ->
      normalized -> matched -> score -> classification) and runs real
      leave-one-out cross-validation (LOO-CV) with a confusion matrix.

  python action_recognizer.py --mode demo-object
      Demonstrates Part B (object-based $1 recognition) by simulating YOLO
      `object_track` coordinate streams (as Anas's tracker will emit). Shows
      that:
        1. The SAME object class ("bottle") performing different trajectories
           triggers different actions.
        2. DIFFERENT object classes ("bottle", "sports ball", "cell phone")
           performing the same trajectory trigger the SAME action.
      Add --draw (requires OpenCV) to drag a virtual tracked object with the
      mouse and watch real-time $1 recognition.

  python action_recognizer.py --mode record-object
      Opens an interactive mouse canvas (requires OpenCV) to record new custom
      object-motion templates into templates/dollar1_object.json.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import socket
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import List, Optional, Tuple

from common import HOST, PORT, recv_msgs, send_msg
from dollar1_recognizer import (
    ActionResult,
    Dollar1Recognizer,
    ObjectTrajectoryTracker,
    Point2D,
    build_default_object_recognizer,
    build_skeleton_templates_from_legacy_dir,
    centroid,
    generate_default_templates,
    normalize,
    path_length,
    resample,
)

BASE_DIR = Path(__file__).resolve().parent
TEMPLATE_DIR = BASE_DIR / "templates"
SKELETON_TEMPLATE_FILE = TEMPLATE_DIR / "dollar1_skeleton.json"
OBJECT_TEMPLATE_FILE = TEMPLATE_DIR / "dollar1_object.json"


# Classes whose movement is NOT an object action: the player's own body moves
# all the time (it is handled by the skeleton recognizer instead).
IGNORED_OBJECT_CLASSES = frozenset({"person"})


def objects_to_object_track(msg: dict) -> Optional[dict]:
    """Convert vision.py's per-frame YOLO `objects` message (see
    VISION_README.md) into a batched `object_track` message, or None when no
    usable object is in it. Uses the normalised centroid (y grows downwards)."""
    tracks = []
    ts = msg.get("timestamp", time.time())
    for obj in msg.get("objects") or ():
        if not isinstance(obj, dict) or obj.get("track_id") is None:
            continue
        if obj.get("class_name") in IGNORED_OBJECT_CLASSES:
            continue
        x, y = obj.get("cx_norm"), obj.get("cy_norm")
        if x is None or y is None:
            continue
        tracks.append({"track_id": obj["track_id"], "label": obj.get("class_name", "object"),
                       "x": float(x), "y": float(y), "coord_space": "normalized",
                       "confidence": float(obj.get("confidence", 1.0)), "timestamp": ts})
    if not tracks:
        return None
    return {"type": "object_track", "timestamp": ts, "coord_space": "normalized", "tracks": tracks}


# ---------------------------------------------------------------------------
# Hub service (consumes Anas's YOLO `object_track` messages -> emits `action`)
# ---------------------------------------------------------------------------
class ActionHubService:
    def __init__(
        self,
        host: str = HOST,
        port: int = PORT,
        object_templates: Path = OBJECT_TEMPLATE_FILE,
        score_threshold: Optional[float] = None,
    ):
        self.host = host
        self.port = port
        self.tracker = ObjectTrajectoryTracker(
            template_path=object_templates,
            score_threshold=score_threshold,
        )
        if not self.tracker.recognizer.templates:
            self.tracker.recognizer = build_default_object_recognizer()
            if score_threshold is not None:
                self.tracker.recognizer.score_threshold = score_threshold
        self.sock: Optional[socket.socket] = None
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        print(
            f"[action] loaded {len(self.tracker.recognizer.templates)} $1 object templates: "
            f"{self.tracker.recognizer.class_names()}"
        )

    def _handle_message(self, sock: socket.socket, msg: dict) -> None:
        if msg.get("type") == "objects":
            # Integration: vision.py (Anas's YOLO26n + ByteTrack) publishes one
            # `objects` message per frame; convert it to this service's
            # batched `object_track` contract instead of adding a second sender.
            msg = objects_to_object_track(msg)
            if msg is None:
                return
        elif msg.get("type") != "object_track":
            return
        # The stale-track worker also mutates the per-object buffers.
        with self.lock:
            results = self.tracker.ingest_message(msg)
        for res in results:
            if res.accepted:
                wire = res.to_hub_message()
                print(
                    f"[action] -> {wire['name']} (score={wire['score']:.3f}, "
                    f"track_id={wire['track_id']}, label={wire['object_label']}, "
                    f"pts={wire['raw_points']}->{wire['resampled_points']})"
                )
                try:
                    send_msg(sock, wire)
                except OSError:
                    pass
            else:
                print(
                    f"[action] rejected track_id={res.track_id} ({res.object_label}): "
                    f"best={res.action} score={res.score:.3f} < {res.threshold:.3f}"
                )

    def _flush_loop(self) -> None:
        while not self.stop_event.wait(0.25):
            with self.lock:
                sock = self.sock
            if sock is None:
                continue
            with self.lock:
                results = self.tracker.flush_stale()
            for res in results:
                if res.accepted:
                    wire = res.to_hub_message()
                    print(
                        f"[action] (flush) -> {wire['name']} (score={wire['score']:.3f}, "
                        f"track_id={wire['track_id']}, label={wire['object_label']})"
                    )
                    try:
                        send_msg(sock, wire)
                    except OSError:
                        pass

    def serve_forever(self) -> None:
        flusher = threading.Thread(target=self._flush_loop, daemon=True, name="action-flush")
        flusher.start()
        warned = False
        try:
            while not self.stop_event.is_set():
                sock = None
                try:
                    sock = socket.create_connection((self.host, self.port), timeout=3.0)
                    sock.settimeout(1.0)
                    send_msg(sock, {"type": "hello", "role": "action_recognizer"})
                    with self.lock:
                        self.sock = sock
                    print(f"[action] connected to hub at {self.host}:{self.port} (waiting for object_track)")
                    warned = False
                    for msg in recv_msgs(sock):
                        if self.stop_event.is_set():
                            break
                        self._handle_message(sock, msg)
                    print("[action] hub disconnected; retrying in 2 s...")
                except OSError as exc:
                    if not warned:
                        print(f"[action] cannot reach hub ({exc}); retrying every 2 s...")
                        warned = True
                finally:
                    with self.lock:
                        self.sock = None
                    if sock is not None:
                        try:
                            sock.close()
                        except OSError:
                            pass
                self.stop_event.wait(2.0)
        except KeyboardInterrupt:
            print("\n[action] stopped.")
        finally:
            self.stop_event.set()


# ---------------------------------------------------------------------------
# Part A Demo: Skeleton-based $1 recognition + real LOO-CV evaluation
# ---------------------------------------------------------------------------
def evaluate_skeleton_loocv(template_dir: Path = TEMPLATE_DIR, score_threshold: float = 0.75) -> dict:
    """Run real leave-one-out cross-validation on AYATLA's recorded MediaPipe
    Pose samples using the $1 recognizer."""
    rec = build_skeleton_templates_from_legacy_dir(template_dir)
    rec.score_threshold = score_threshold
    classes = rec.class_names()
    confusion = {c: defaultdict(int) for c in classes}
    total = 0
    correct = 0
    accepted_correct = 0
    scores_correct: List[float] = []

    for tmpl in rec.templates:
        # Leave out the SAME sample_index across streams (for jump, both wrists
        # come from the same recording!) so evaluation has zero data leakage.
        origin = tmpl.metadata.get("origin_file")
        sample_idx = tmpl.metadata.get("sample_index")
        res = rec.recognize(
            tmpl.raw_points,
            duration=1.0,
            stream=tmpl.stream,
            threshold=score_threshold,
            exclude_template=tmpl,
        )
        # Re-run strictly excluding any template from the same recording file+index
        # to guarantee fair per-recording evaluation.
        filtered = [
            t for t in rec.templates
            if not (t.metadata.get("origin_file") == origin and t.metadata.get("sample_index") == sample_idx)
        ]
        sub_rec = Dollar1Recognizer(
            templates=filtered,
            n_points=rec.n_points,
            square_size=rec.square_size,
            rotation_invariant=rec.rotation_invariant,
            uniform_scale=rec.uniform_scale,
            angle_range=rec.angle_range,
            score_threshold=score_threshold,
            source="skeleton",
        )
        res = sub_rec.recognize(tmpl.raw_points, duration=1.0, stream=tmpl.stream)
        pred = res.action or "NONE"
        confusion[tmpl.name][pred] += 1
        total += 1
        if pred == tmpl.name:
            correct += 1
            scores_correct.append(res.score)
            if res.accepted:
                accepted_correct += 1

    return {
        "total": total,
        "correct": correct,
        "accuracy": (correct / total) if total else 0.0,
        "accepted_correct": accepted_correct,
        "accepted_accuracy": (accepted_correct / total) if total else 0.0,
        "mean_correct_score": (sum(scores_correct) / len(scores_correct)) if scores_correct else 0.0,
        "classes": classes,
        "confusion": {c: dict(confusion[c]) for c in classes},
        "threshold": score_threshold,
    }


def run_demo_skeleton(template_dir: Path = TEMPLATE_DIR, score_threshold: float = 0.75) -> None:
    print("=" * 72)
    print("PART A DEMO: Skeleton-Based $1 Unistroke Action Recognition")
    print("=" * 72)
    rec = build_skeleton_templates_from_legacy_dir(template_dir)
    rec.score_threshold = score_threshold
    print(f"Loaded {len(rec.templates)} real MediaPipe Pose trajectories across {rec.class_names()}")
    print(
        f"Config: N={rec.n_points}, size={rec.square_size}, "
        f"rotation_invariant={rec.rotation_invariant}, uniform_scale={rec.uniform_scale}, "
        f"angle_range=+/-{math.degrees(rec.angle_range):.1f} deg, threshold={score_threshold:.2f}\n"
    )

    # Full step-by-step pipeline trace on one real sample (squat #0)
    sample = next((t for t in rec.templates if t.name == "squat"), rec.templates[0])
    rs = resample(sample.raw_points, rec.n_points)
    nm = normalize(
        sample.raw_points,
        n=rec.n_points,
        size=rec.square_size,
        rotation_invariant=rec.rotation_invariant,
        uniform_scale=rec.uniform_scale,
    )
    origin = sample.metadata.get("origin_file")
    sidx = sample.metadata.get("sample_index")
    sub_rec = Dollar1Recognizer(
        templates=[
            t for t in rec.templates
            if not (t.metadata.get("origin_file") == origin and t.metadata.get("sample_index") == sidx)
        ],
        n_points=rec.n_points,
        square_size=rec.square_size,
        rotation_invariant=rec.rotation_invariant,
        uniform_scale=rec.uniform_scale,
        angle_range=rec.angle_range,
        score_threshold=score_threshold,
        source="skeleton",
    )
    trace = sub_rec.recognize(sample.raw_points, duration=1.0, stream=sample.stream)

    print(f"--- Pipeline Trace (held-out recording: {origin} sample #{sidx}, landmark={sample.stream}) ---")
    print(f"1. Landmark extraction : {len(sample.raw_points)} raw (x, y) points, first={tuple(round(v,3) for v in sample.raw_points[0])}, last={tuple(round(v,3) for v in sample.raw_points[-1])}")
    print(f"2. Trajectory length   : {path_length(sample.raw_points):.3f} shoulder widths")
    print(f"3. Resampling (N={rec.n_points})  : {len(rs)} equidistant points")
    print(f"4. Normalization       : centroid={tuple(round(v,5) for v in centroid(nm))}, uniform_scale={rec.uniform_scale}, size={rec.square_size}")
    print(f"5. Template matching   : per-class scores = {trace.all_scores}")
    print(f"6. Best distance/score : d={trace.best_distance:.2f}, score={trace.score:.4f} (threshold={trace.threshold:.2f})")
    print(f"7. Classification      : action='{trace.action}', accepted={trace.accepted}\n")

    # Full leave-one-out cross-validation across all real recordings
    ev = evaluate_skeleton_loocv(template_dir, score_threshold=score_threshold)
    print("--- Leave-One-Out Cross-Validation (real recorded templates) ---")
    print(f"Total trajectories evaluated : {ev['total']}")
    print(f"Top-1 correct (unthresholded): {ev['correct']}/{ev['total']} ({ev['accuracy']*100:.1f}%)")
    print(f"Accepted & correct (t={score_threshold:.2f}) : {ev['accepted_correct']}/{ev['total']} ({ev['accepted_accuracy']*100:.1f}%)")
    print(f"Mean score on correct matches: {ev['mean_correct_score']:.4f}\n")
    classes = ev["classes"]
    header = "actual \\ pred".ljust(14) + "".join(c[:10].rjust(11) for c in classes)
    print(header)
    print("-" * len(header))
    for actual in classes:
        row = actual.ljust(14) + "".join(str(ev["confusion"][actual].get(pred, 0)).rjust(11) for pred in classes)
        print(row)


# ---------------------------------------------------------------------------
# Part B Demo: Object-based $1 recognition (simulated YOLO `object_track` stream)
# ---------------------------------------------------------------------------
def _noisy(points: List[Point2D], sigma: float = 0.008, seed: int = 42) -> List[Point2D]:
    rng = random.Random(seed)
    return [(x + rng.gauss(0.0, sigma), y + rng.gauss(0.0, sigma)) for x, y in points]


def _simulate_track_messages(
    track_id: int,
    label: str,
    points: List[Point2D],
    t0: float,
    dt: float = 0.033,
) -> List[dict]:
    msgs = []
    t = t0
    for x, y in points:
        msgs.append({
            "type": "object_track",
            "track_id": track_id,
            "label": label,
            "x": round(x, 4),
            "y": round(y, 4),
            "coord_space": "normalized",
            "confidence": 0.91,
            "timestamp": round(t, 3),
        })
        t += dt
    # Pause frames trigger idle segmentation (object stops moving briefly).
    lx, ly = points[-1]
    for _ in range(14):
        msgs.append({
            "type": "object_track",
            "track_id": track_id,
            "label": label,
            "x": round(lx, 4),
            "y": round(ly, 4),
            "coord_space": "normalized",
            "confidence": 0.91,
            "timestamp": round(t, 3),
        })
        t += dt
    return msgs


def run_demo_object(object_templates: Path = OBJECT_TEMPLATE_FILE, score_threshold: float = 0.72) -> None:
    print("=" * 72)
    print("PART B DEMO: Object-Based $1 Unistroke Action Recognition")
    print("=" * 72)
    if not object_templates.exists():
        generate_default_templates(TEMPLATE_DIR)
    tracker = ObjectTrajectoryTracker(template_path=object_templates, score_threshold=score_threshold)
    ref = build_default_object_recognizer()
    ref_map = {t.name: t.raw_points for t in ref.templates}

    # Test cases deliberately prove pattern-based recognition (NOT class detection):
    cases: List[Tuple[str, int, str, str, int]] = [
        ("Same class 'bottle', CW circle", 1, "bottle", "obj_circle_cw", 1),
        ("Same class 'bottle', swipe left", 2, "bottle", "obj_swipe_left", 2),
        ("Same class 'bottle', zigzag", 3, "bottle", "obj_zigzag", 3),
        ("Different class 'sports ball', CW circle", 4, "sports ball", "obj_circle_cw", 4),
        ("Different class 'cell phone', CW circle", 5, "cell phone", "obj_circle_cw", 5),
        ("Different class 'cup', checkmark", 6, "cup", "obj_check", 6),
        ("Different class 'remote', swipe up", 7, "remote", "obj_swipe_up", 7),
        ("Different class 'book', CCW circle", 8, "book", "obj_circle_ccw", 8),
        ("Different class 'bottle', swipe down", 9, "bottle", "obj_swipe_down", 9),
        ("Different class 'bottle', swipe right", 10, "bottle", "obj_swipe_right", 10),
    ]

    t = 100.0
    hits = 0
    print(f"Loaded {len(tracker.recognizer.templates)} object templates: {tracker.recognizer.class_names()}\n")
    print(f"{'Scenario':<42} {'Track':<6} {'Expected':<16} {'Predicted':<16} {'Score':<7} {'OK'}")
    print("-" * 96)
    for desc, tid, label, pattern, seed in cases:
        pts = _noisy(ref_map[pattern], sigma=0.008, seed=seed)
        # Scale and shift slightly to prove translation + scale invariance.
        pts = [(0.5 + (x - 0.5) * 0.8 + 0.04, 0.5 + (y - 0.5) * 0.8 - 0.03) for x, y in pts]
        msgs = _simulate_track_messages(tid, label, pts, t0=t)
        t += 2.0
        fired: List[ActionResult] = []
        for m in msgs:
            fired.extend(tracker.ingest_message(m))
        res = fired[0] if fired else None
        pred = res.action if res else "NONE"
        sc = f"{res.score:.3f}" if res else "0.000"
        ok = res is not None and res.accepted and pred == pattern
        if ok:
            hits += 1
        print(f"{desc:<42} #{tid:<5} {pattern:<16} {pred:<16} {sc:<7} {'PASS' if ok else 'FAIL'}")

    print(f"\nSimulated YOLO object-track demo: {hits}/{len(cases)} matched (Gaussian noise sigma=0.008, shifted/scaled).")
    print("Note: These are synthetic simulated tracks demonstrating the pipeline — NOT real YOLO test accuracy.")


# ---------------------------------------------------------------------------
# Interactive OpenCV mouse canvas (live demo & recording for object actions)
# ---------------------------------------------------------------------------
def run_object_canvas(record: bool = False, object_templates: Path = OBJECT_TEMPLATE_FILE) -> None:
    try:
        import cv2
        import numpy as np
    except ImportError:
        print("[action] OpenCV/NumPy required for --draw / record-object mode.")
        print("         Install via Setup.bat or: pip install opencv-contrib-python numpy")
        sys.exit(1)

    rec = Dollar1Recognizer.load_json(object_templates) if object_templates.exists() else build_default_object_recognizer()
    names = rec.class_names() or ["obj_circle_cw", "obj_zigzag", "obj_check"]
    selected = 0
    drawing = False
    points: List[Point2D] = []
    start_t = 0.0
    last_text = "Drag mouse to draw an object trajectory (Q to quit)"
    w, h = 900, 600

    def on_mouse(event, x, y, flags, param):
        nonlocal drawing, points, start_t, last_text
        if event == cv2.EVENT_LBUTTONDOWN:
            drawing = True
            points = [(x / w, y / h)]
            start_t = time.monotonic()
        elif event == cv2.EVENT_MOUSEMOVE and drawing:
            points.append((x / w, y / h))
        elif event == cv2.EVENT_LBUTTONUP and drawing:
            drawing = False
            dur = max(0.05, time.monotonic() - start_t)
            if len(points) >= 6:
                if record:
                    name = names[selected]
                    rec.add_template(name, points, source="recorded_canvas", stream="object")
                    rec.save_json(object_templates)
                    last_text = f"Saved template for '{name}' ({len(points)} pts)"
                else:
                    res = rec.recognize(points, duration=dur, stream="object", object_label="virtual_object")
                    last_text = (
                        f"{res.action}  score={res.score:.3f}  "
                        f"accepted={res.accepted}  pts={res.raw_points}->{res.resampled_points}"
                    )
                    print("[canvas]", json.dumps(res.to_hub_message()))

    win = "AYATLA $1 Object Trajectory " + ("Recorder" if record else "Live Demo")
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        canvas = np.full((h, w, 3), (20, 11, 11), dtype=np.uint8)
        for i in range(1, len(points)):
            p1 = (int(points[i - 1][0] * w), int(points[i - 1][1] * h))
            p2 = (int(points[i][0] * w), int(points[i][1] * h))
            cv2.line(canvas, p1, p2, (208, 123, 232), 4)
        if points:
            p_last = (int(points[-1][0] * w), int(points[-1][1] * h))
            cv2.circle(canvas, p_last, 10, (255, 140, 140), -1)
        cv2.putText(canvas, last_text, (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (242, 242, 252), 2)
        if record:
            cv2.putText(
                canvas,
                f"Target class (N/P to switch): {names[selected]}  |  Q quit",
                (20, h - 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (166, 225, 92),
                1,
            )
        cv2.imshow(win, canvas)
        key = cv2.waitKey(16) & 0xFF
        if key == ord("q"):
            break
        elif record and key == ord("n"):
            selected = (selected + 1) % len(names)
        elif record and key == ord("p"):
            selected = (selected - 1) % len(names)
    cv2.destroyAllWindows()


def main() -> None:
    ap = argparse.ArgumentParser(description="AYATLA Phase IV $1 Action Recognition")
    ap.add_argument(
        "--mode",
        choices=("hub", "demo-skeleton", "demo-object", "record-object"),
        default="demo-skeleton",
    )
    ap.add_argument("--host", default=HOST)
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--threshold", type=float, default=None, help="override $1 acceptance score threshold")
    ap.add_argument("--draw", action="store_true", help="open mouse canvas for demo-object")
    ap.add_argument("--templates", type=Path, default=TEMPLATE_DIR)
    args = ap.parse_args()

    obj_path = args.templates / "dollar1_object.json"
    if args.mode == "hub":
        ActionHubService(args.host, args.port, obj_path, args.threshold).serve_forever()
    elif args.mode == "demo-skeleton":
        run_demo_skeleton(args.templates, 0.75 if args.threshold is None else args.threshold)
    elif args.mode == "demo-object":
        if args.draw:
            run_object_canvas(record=False, object_templates=obj_path)
        else:
            run_demo_object(obj_path, 0.72 if args.threshold is None else args.threshold)
    elif args.mode == "record-object":
        run_object_canvas(record=True, object_templates=obj_path)


if __name__ == "__main__":
    main()

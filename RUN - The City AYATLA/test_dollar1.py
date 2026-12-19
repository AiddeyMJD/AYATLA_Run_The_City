"""Unit and hub integration tests for Phase IV $1 action recognition.

Run: python test_dollar1.py
Requires only the Python standard library (no webcam, YOLO, or MediaPipe needed).
"""
from __future__ import annotations

import math
import queue
import socket
import threading
import unittest
from pathlib import Path

from action_recognizer import ActionHubService, evaluate_skeleton_loocv
from common import HOST, send_msg, recv_msgs
from dollar1_recognizer import (
    NUM_POINTS,
    SQUARE_SIZE,
    Dollar1Recognizer,
    ObjectTrajectoryTracker,
    SkeletonActionRecognizer,
    build_default_object_recognizer,
    build_skeleton_templates_from_legacy_dir,
    centroid,
    distance_at_best_angle,
    indicative_angle,
    normalize,
    parse_object_track_message,
    path_length,
    resample,
    rotate_by,
    scale_to,
    translate_to,
)
from hub import Hub

TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"


class Dollar1AlgorithmTests(unittest.TestCase):
    def test_resample_produces_exact_equidistant_count(self):
        pts = [(0.0, 0.0), (10.0, 0.0), (10.0, 30.0)]
        r = resample(pts, NUM_POINTS)
        self.assertEqual(len(r), NUM_POINTS)
        self.assertAlmostEqual(r[0][0], 0.0, places=5)
        self.assertAlmostEqual(r[-1][1], 30.0, places=5)
        expected = path_length(pts) / (NUM_POINTS - 1)
        steps = [math.hypot(r[i][0] - r[i - 1][0], r[i][1] - r[i - 1][1]) for i in range(1, len(r))]
        # On straight segments (all but the single step spanning the 90-deg corner),
        # chord length equals the exact arc-length interval.
        off_interval = [s for s in steps[:-1] if abs(s - expected) > 1e-3]
        self.assertLessEqual(len(off_interval), 1)
        self.assertAlmostEqual(path_length(r), path_length(pts), delta=0.2)

    def test_translation_and_scale_normalization(self):
        pts = [(10.0, 20.0), (30.0, 20.0), (30.0, 60.0)]
        norm = normalize(pts, n=64, size=SQUARE_SIZE, rotation_invariant=False, uniform_scale=False)
        cx, cy = centroid(norm)
        self.assertAlmostEqual(cx, 0.0, places=4)
        self.assertAlmostEqual(cy, 0.0, places=4)
        xs = [p[0] for p in norm]
        ys = [p[1] for p in norm]
        self.assertAlmostEqual(max(xs) - min(xs), SQUARE_SIZE, places=2)
        self.assertAlmostEqual(max(ys) - min(ys), SQUARE_SIZE, places=2)

    def test_uniform_scale_preserves_aspect_ratio(self):
        pts = [(0.0, 0.0), (100.0, 0.0), (100.0, 10.0)]
        scaled = scale_to(pts, SQUARE_SIZE, uniform=True)
        w = max(p[0] for p in scaled) - min(p[0] for p in scaled)
        h = max(p[1] for p in scaled) - min(p[1] for p in scaled)
        self.assertAlmostEqual(w / h, 10.0, places=3)

    def test_rotation_invariance_with_classic_dollar1(self):
        # Construct an L-shape and match it rotated by +30 degrees.
        base = [(0.0, 0.0), (0.0, 50.0), (0.0, 100.0), (40.0, 100.0), (80.0, 100.0)]
        rotated = rotate_by(base, math.radians(30.0))
        rec = Dollar1Recognizer(rotation_invariant=True, uniform_scale=False, score_threshold=0.8)
        rec.add_template("l_shape", base)
        res = rec.recognize(rotated)
        self.assertEqual(res.action, "l_shape")
        self.assertTrue(res.accepted)
        self.assertGreater(res.score, 0.95)

    def test_golden_section_search_finds_minimum(self):
        base = normalize([(0.0, 0.0), (50.0, 0.0), (50.0, 50.0)], rotation_invariant=False)
        tilted = rotate_by(base, math.radians(12.0))
        d0 = distance_at_best_angle(tilted, base, math.radians(-45), math.radians(45))
        self.assertLess(d0, 5.0)

    def test_directional_mode_distinguishes_opposite_swipes(self):
        rec = build_default_object_recognizer()
        left_pts = [(0.8 - 0.5 * i / 20, 0.5) for i in range(21)]
        right_pts = [(0.2 + 0.5 * i / 20, 0.5) for i in range(21)]
        up_pts = [(0.5, 0.8 - 0.5 * i / 20) for i in range(21)]
        down_pts = [(0.5, 0.2 + 0.5 * i / 20) for i in range(21)]
        self.assertEqual(rec.recognize(left_pts).action, "obj_swipe_left")
        self.assertEqual(rec.recognize(right_pts).action, "obj_swipe_right")
        self.assertEqual(rec.recognize(up_pts).action, "obj_swipe_up")
        self.assertEqual(rec.recognize(down_pts).action, "obj_swipe_down")


class SkeletonRecognitionTests(unittest.TestCase):
    def test_real_recorded_templates_loocv(self):
        ev = evaluate_skeleton_loocv(TEMPLATE_DIR, score_threshold=0.75)
        self.assertGreaterEqual(ev["total"], 30)
        # Real human recordings should achieve strong leave-one-out accuracy.
        self.assertGreaterEqual(ev["accuracy"], 0.90)

    def test_skeleton_realtime_buffer_triggers_once_and_resets(self):
        rec = build_skeleton_templates_from_legacy_dir(TEMPLATE_DIR)
        skel = SkeletonActionRecognizer(recognizer=rec, classify_interval=0.05, cooldown=0.8)
        # Use a real squat nose trajectory fed frame-by-frame (exclude #0 from templates
        # so the streaming test evaluates out-of-sample generalization too).
        squat_tmpl = next(t for t in rec.templates if t.name == "squat")
        sub_rec = Dollar1Recognizer(
            templates=[t for t in rec.templates if t is not squat_tmpl],
            rotation_invariant=rec.rotation_invariant,
            uniform_scale=rec.uniform_scale,
            angle_range=rec.angle_range,
            score_threshold=0.75,
            source="skeleton",
        )
        skel = SkeletonActionRecognizer(recognizer=sub_rec, classify_interval=0.05, cooldown=0.8)
        fired = []
        t = 10.0
        for x, y in squat_tmpl.raw_points:
            feats = {"nose": (x, y), "shoulder": (0.0, 0.0), "left_wrist": None, "right_wrist": None}
            res = skel.update(feats, t)
            if res is not None:
                fired.append(res)
            t += 0.033
        self.assertTrue(fired, "Expected skeleton recognizer to fire on real squat trajectory")
        self.assertEqual(fired[0].action, "squat")
        self.assertTrue(fired[0].accepted)
        msg = fired[0].to_hub_message()
        self.assertEqual(msg["type"], "action")
        self.assertEqual(msg["source"], "skeleton")


class ObjectRecognitionTests(unittest.TestCase):
    def test_parse_single_and_batched_pixel_and_normalized(self):
        single = {"type": "object_track", "track_id": 1, "label": "bottle", "x": 640, "y": 360,
                  "coord_space": "pixel", "frame_width": 1280, "frame_height": 720, "timestamp": 1.0}
        out = parse_object_track_message(single)
        self.assertEqual(len(out), 1)
        self.assertAlmostEqual(out[0]["x"], 0.5, places=4)
        self.assertAlmostEqual(out[0]["y"], 0.5, places=4)

        batch = {
            "type": "object_track", "frame_width": 1000, "frame_height": 500, "timestamp": 2.0,
            "tracks": [{"track_id": 9, "label": "ball", "bbox": [200, 100, 400, 300], "confidence": 0.85}],
        }
        out2 = parse_object_track_message(batch)
        self.assertEqual(len(out2), 1)
        self.assertEqual(out2[0]["track_id"], 9)
        self.assertAlmostEqual(out2[0]["x"], 0.3, places=4)
        self.assertAlmostEqual(out2[0]["y"], 0.4, places=4)

    def test_pattern_independent_of_object_class(self):
        ref = {t.name: t.raw_points for t in build_default_object_recognizer().templates}
        tracker = ObjectTrajectoryTracker(recognizer=build_default_object_recognizer())
        # Same class ("bottle") performing two DIFFERENT motions -> DIFFERENT actions.
        for tid, pat in [(1, "obj_circle_cw"), (2, "obj_zigzag")]:
            t = 1.0
            for x, y in ref[pat]:
                tracker.update(tid, x, y, label="bottle", timestamp=t)
                t += 0.03
        r1 = tracker.flush_track(1, now=3.0)
        r2 = tracker.flush_track(2, now=3.0)
        self.assertEqual(r1.action, "obj_circle_cw")
        self.assertEqual(r2.action, "obj_zigzag")
        self.assertEqual(r1.object_label, "bottle")
        self.assertEqual(r2.object_label, "bottle")

        # DIFFERENT classes ("cup", "cell phone") performing SAME motion -> SAME action.
        for tid, lbl in [(3, "cup"), (4, "cell phone")]:
            t = 5.0
            for x, y in ref["obj_circle_ccw"]:
                tracker.update(tid, x, y, label=lbl, timestamp=t)
                t += 0.03
        r3 = tracker.flush_track(3, now=7.0)
        r4 = tracker.flush_track(4, now=7.0)
        self.assertEqual(r3.action, "obj_circle_ccw")
        self.assertEqual(r4.action, "obj_circle_ccw")

    def test_interleaved_multi_object_tracking(self):
        ref = {t.name: t.raw_points for t in build_default_object_recognizer().templates}
        tracker = ObjectTrajectoryTracker(recognizer=build_default_object_recognizer())
        p_up = ref["obj_swipe_up"]
        p_down = ref["obj_swipe_down"]
        t = 10.0
        for i in range(max(len(p_up), len(p_down))):
            if i < len(p_up):
                tracker.update(10, p_up[i][0], p_up[i][1], label="remote", timestamp=t)
            if i < len(p_down):
                tracker.update(20, p_down[i][0], p_down[i][1], label="bottle", timestamp=t)
            t += 0.03
        self.assertEqual(tracker.flush_track(10, now=t + 0.5).action, "obj_swipe_up")
        self.assertEqual(tracker.flush_track(20, now=t + 0.5).action, "obj_swipe_down")


class HubActionRelayTests(unittest.TestCase):
    def test_hub_relays_object_track_and_action_end_to_end(self):
        hub = Hub(port=0)
        th = threading.Thread(target=hub.serve_forever, daemon=True)
        th.start()
        self.assertTrue(hub.ready.wait(3))

        def open_client(role):
            s = socket.create_connection((HOST, hub.port), timeout=2)
            q = queue.Queue()
            send_msg(s, {"type": "hello", "role": role})
            t = threading.Thread(target=lambda: [q.put(m) for m in recv_msgs(s)], daemon=True)
            t.start()
            # Consume initial state broadcast.
            self.assertEqual(q.get(timeout=3)["type"], "state")
            return s, q

        yolo_sock, yolo_q = open_client("object_tracker")
        game_sock, game_q = open_client("game")
        svc_sock, svc_q = open_client("action_recognizer")
        svc = ActionHubService(host=HOST, port=hub.port)

        try:
            ref_pts = {t.name: t.raw_points for t in build_default_object_recognizer().templates}["obj_circle_cw"]
            t = 50.0
            for x, y in ref_pts:
                send_msg(yolo_sock, {
                    "type": "object_track", "track_id": 7, "label": "bottle",
                    "x": x, "y": y, "coord_space": "normalized", "confidence": 0.92, "timestamp": t,
                })
                t += 0.03
            # Pause frames trigger idle completion inside ActionHubService.
            lx, ly = ref_pts[-1]
            for _ in range(15):
                send_msg(yolo_sock, {
                    "type": "object_track", "track_id": 7, "label": "bottle",
                    "x": lx, "y": ly, "coord_space": "normalized", "confidence": 0.92, "timestamp": t,
                })
                t += 0.03

            # Drain object_track messages received by action_recognizer and process them.
            for _ in range(len(ref_pts) + 15):
                msg = svc_q.get(timeout=3)
                svc._handle_message(svc_sock, msg)

            action_msg = game_q.get(timeout=3)
            # Drain any forwarded object_track messages until we get the `action`.
            while action_msg.get("type") != "action":
                action_msg = game_q.get(timeout=3)
            self.assertEqual(action_msg["source"], "object")
            self.assertEqual(action_msg["name"], "obj_circle_cw")
            self.assertEqual(action_msg["object_label"], "bottle")
            self.assertEqual(action_msg["track_id"], 7)
            self.assertTrue(action_msg["accepted"])
        finally:
            for s in (yolo_sock, game_sock, svc_sock):
                try:
                    s.close()
                except OSError:
                    pass
            hub.stop()
            th.join(timeout=3)


if __name__ == "__main__":
    unittest.main(verbosity=2)

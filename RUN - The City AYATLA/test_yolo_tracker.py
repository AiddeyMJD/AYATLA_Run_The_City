"""Tests for Anas's YOLO tracking wrapper (yolo_tracker.py) - no torch, no weights.

    python -B -m unittest -v test_yolo_tracker

A stand-in `ultralytics.YOLO` returns scripted detections in the same shape as
Ultralytics results (boxes.xyxy / conf / cls / id with .cpu().numpy()), so the
wrapper's own logic is tested: persistent IDs, trajectories, lost tracks, the
`objects` hub message documented for Youssef and Lydia, the power-up rule,
the model fallback chain and drawing. The real model is checked live
(TEST_AND_DEMO.md in docs/handoff/anas).
"""
import sys
import threading
import types
import unittest

import numpy as np

from test_hub import FakeClient


class _T:                                   # tensor stand-in: .cpu().numpy()
    def __init__(self, a):
        self.a = np.asarray(a)

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class _Boxes:
    def __init__(self, dets, with_ids=True):
        self.xyxy = _T([d[0] for d in dets])
        self.conf = _T([d[1] for d in dets])
        self.cls = _T([d[2] for d in dets])
        self.id = _T([d[3] for d in dets]) if with_ids else None

    def __len__(self):
        return len(self.xyxy.a)


class FakeYOLO:
    script = []                            # list of frames; each = list of (xyxy, conf, cls, id)
    refuse = set()                         # model names that "fail to download"
    calls = []

    def __init__(self, name):
        if name in FakeYOLO.refuse:
            raise RuntimeError("download failed")
        self.name = name
        self.names = {0: "person", 39: "bottle", 67: "cell phone"}
        self.i = 0

    def track(self, **kw):
        FakeYOLO.calls.append(kw)
        dets = FakeYOLO.script[min(self.i, len(FakeYOLO.script) - 1)] if FakeYOLO.script else []
        self.i += 1
        return [types.SimpleNamespace(boxes=_Boxes(dets) if dets else None)]


sys.modules["ultralytics"] = types.SimpleNamespace(YOLO=FakeYOLO)
import yolo_tracker as yt                  # noqa: E402  (after the stand-in)


def bottle(x, y, tid=7, conf=0.8):
    return ([x - 20, y - 40, x + 20, y + 40], conf, 39, tid)


class TrackerTests(unittest.TestCase):
    def setUp(self):
        FakeYOLO.script, FakeYOLO.refuse, FakeYOLO.calls = [], set(), []
        self.frame = np.zeros((720, 1280, 3), np.uint8)

    def test_persistent_id_and_trajectory(self):
        FakeYOLO.script = [[bottle(100 + 10 * i, 300)] for i in range(40)]
        t = yt.YoloTracker()
        for i in range(40):
            objs = t.update(self.frame, i / 15)
        self.assertEqual(len(objs), 1)
        o = objs[0]
        self.assertEqual((o.track_id, o.class_name), (7, "bottle"))
        self.assertEqual(o.age_frames, 40)
        self.assertEqual(len(o.trajectory), yt.DEFAULT_TRAJECTORY_LEN)     # capped
        self.assertEqual(o.trajectory[-1], (490.0, 300.0))                  # newest last
        kw = FakeYOLO.calls[-1]
        self.assertTrue(kw["persist"])
        self.assertEqual(kw["tracker"], "bytetrack.yaml")
        self.assertEqual(set(kw["classes"]), set(yt.AYATLA_CLASS_IDS))

    def test_lost_track_history_is_dropped(self):
        FakeYOLO.script = [[bottle(100, 300)], [], [bottle(100, 300)]]
        t = yt.YoloTracker()
        t.update(self.frame, 0)
        self.assertEqual(t.update(self.frame, 0.1), [])
        self.assertEqual(t.update(self.frame, 0.2)[0].age_frames, 1)       # starts fresh

    def test_hub_message_matches_documented_schema(self):
        FakeYOLO.script = [[bottle(140, 280, tid=3, conf=0.87)]]
        t = yt.YoloTracker()
        objs = t.update(self.frame, 0)
        m = t.to_hub_message(objs, 1280, 720, 1734370000.12)
        self.assertEqual(m["type"], "objects")
        self.assertEqual(m["image_size"], {"w": 1280, "h": 720})
        o = m["objects"][0]
        for key in ("track_id", "class_id", "class_name", "confidence", "bbox_xyxy", "centroid",
                    "cx_norm", "cy_norm", "bbox_norm", "trajectory", "trajectory_norm", "age_frames"):
            self.assertIn(key, o)
        self.assertAlmostEqual(o["cx_norm"], 140 / 1280, places=3)
        self.assertAlmostEqual(o["cy_norm"], 280 / 720, places=3)
        self.assertTrue(all(0 <= v <= 1 for v in o["bbox_norm"]))

    def test_powerup_needs_object_held_high_for_half_a_second(self):
        t = yt.YoloTracker()
        high = [yt.TrackedObject(1, 39, "bottle", 0.9, (0, 0, 10, 10), (640.0, 100.0))]
        person_high = [yt.TrackedObject(2, 0, "person", 0.9, (0, 0, 10, 10), (640.0, 100.0))]
        low = [yt.TrackedObject(1, 39, "bottle", 0.9, (0, 0, 10, 10), (640.0, 600.0))]
        self.assertIsNone(t.powerup_gesture(person_high, 720, 0.0))        # people never count
        self.assertIsNone(t.powerup_gesture(person_high, 720, 1.0))
        self.assertIsNone(t.powerup_gesture(high, 720, 2.0))
        self.assertIsNone(t.powerup_gesture(high, 720, 2.3))
        self.assertEqual(t.powerup_gesture(high, 720, 2.6), "object_power_up")
        self.assertIsNone(t.powerup_gesture(high, 720, 3.5))               # once per hold
        self.assertIsNone(t.powerup_gesture(low, 720, 4.0))                # lowered: re-armed
        t.powerup_gesture(high, 720, 5.0)
        self.assertEqual(t.powerup_gesture(high, 720, 5.6), "object_power_up")

    def test_detection_without_tracker_ids_still_works(self):
        t = yt.YoloTracker()
        t.model.track = lambda **kw: [types.SimpleNamespace(boxes=_Boxes([bottle(100, 300)], with_ids=False))]
        self.assertEqual(t.update(self.frame, 0)[0].track_id, 1)

    def test_model_fallback_chain(self):
        FakeYOLO.refuse = {"yolo26n.pt"}
        self.assertEqual(yt.YoloTracker().model_name, "yolo11n.pt")
        FakeYOLO.refuse = set(yt.MODEL_FALLBACKS)
        with self.assertRaises(RuntimeError):
            yt.YoloTracker()

    def test_draw_and_reset(self):
        FakeYOLO.script = [[bottle(100, 300)], [bottle(120, 300)]]
        t = yt.YoloTracker()
        t.update(self.frame, 0)
        objs = t.update(self.frame, 0.1)
        frame = self.frame.copy()
        t.draw(frame, objs)
        self.assertGreater(int(frame.sum()), 0)
        t.reset()
        self.assertEqual(t.last_objects, [])


class HubObjectsTests(unittest.TestCase):
    def test_objects_forwarded_and_not_logged(self):
        from hub import Hub, quiet_log
        hub = Hub(port=0)
        threading.Thread(target=hub.serve_forever, daemon=True).start()
        self.assertTrue(hub.ready.wait(3))
        clients = [FakeClient(hub.port, r) for r in ("vision", "game", "ar")]
        try:
            for c in clients:
                c.next()
            msg = {"type": "objects", "frame_id": 1, "timestamp": 1.0,
                   "image_size": {"w": 1280, "h": 720}, "objects": []}
            clients[0].send(msg)
            self.assertEqual(clients[1].next(), msg)          # game
            self.assertEqual(clients[2].next(), msg)          # Lydia's AR client
            self.assertTrue(quiet_log(msg))
        finally:
            for c in clients:
                c.close()
            hub.stop()


if __name__ == "__main__":
    unittest.main(verbosity=2)

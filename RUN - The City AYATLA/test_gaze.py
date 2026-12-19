"""Tests for the Phase IV gaze work: python test_gaze.py  (no camera needed).

These check that the pipeline behaves as designed on SYNTHETIC inputs. They
are software tests, not evidence of real-world gaze accuracy (that comes from
the calibration/validation logs of real participants)."""
import json
import os
import random
import tempfile
import threading
import time
import unittest
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np

import gaze
from adaptation import (AdaptationArbiter, GazeAdaptation, classify_zone, SAFETY, ADAPTIVE,
                        HUD_DIM_ALPHA)
from gaze_heatmap import GazeRecorder, density, zone_shares


def synth(x, y, rng, noise=0.01):
    """Features a person might produce looking at (x, y): a smooth, slightly
    non-linear function of the target plus noise."""
    return {"h": (x - 0.5) * 0.25 + 0.03 * (x - 0.5) ** 2 + rng.gauss(0, noise),
            "v": (y - 0.5) * 0.12 + rng.gauss(0, noise),
            "yaw": (x - 0.5) * 0.10 + rng.gauss(0, noise / 2),
            "pitch": 0.45 + (y - 0.5) * 0.08 + rng.gauss(0, noise / 2),
            "face_x": 0.5, "face_y": 0.3, "face_scale": 0.12, "open": 0.3, "eye_px": 14.0}


class GazeMathTests(unittest.TestCase):
    def test_fit_recovers_mapping(self):
        rng = random.Random(0)
        samples = {i: {"target": t, "features": [synth(*t, rng) for _ in range(25)]}
                   for i, t in enumerate(gaze.CALIBRATION_TARGETS)}
        model, rep = gaze.fit_gaze_model(samples)
        self.assertIsNotNone(model)
        pred = model.predict(gaze.feature_vector(synth(0.3, 0.7, rng, noise=0)))[0]
        self.assertLess(gaze.screen_error(pred, (0.3, 0.7))[0], 0.05)
        self.assertLess(rep["cv_error"], 0.12)
        again = gaze.GazeModel.from_json(json.loads(json.dumps(model.to_json())))
        np.testing.assert_allclose(again.predict(np.zeros(4)), model.predict(np.zeros(4)))

    def test_too_few_targets_fails(self):
        rng = random.Random(1)
        samples = {i: {"target": t, "features": [synth(*t, rng) for _ in range(20)]}
                   for i, t in enumerate(gaze.CALIBRATION_TARGETS[:4])}
        model, rep = gaze.fit_gaze_model(samples)
        self.assertIsNone(model)
        self.assertIn("targets", rep["error"])

    def test_calibrator_end_to_end(self):
        rng = random.Random(2)
        cal = gaze.GazeCalibrator(validate=True)
        t = 0.0
        cal.start(t)
        result, seen_targets = None, set()
        while result is None and t < 120:
            t += 1 / 30
            idx = min(cal.index, cal.total - 1)
            target = cal.points[idx][1]
            msg = cal.update(synth(*target, rng), 1.0, t)
            if msg and msg.get("done"):
                result = msg
            elif msg:
                seen_targets.add(tuple(msg["target"]))
        self.assertTrue(result["ok"], result)
        self.assertEqual(len(seen_targets), 13)
        self.assertIn(result["quality"], ("good", "fair"))
        self.assertLess(result["validation_error"], 0.1)
        self.assertLess(t, 40)                        # whole procedure ~26 s at 30 fps

    def test_calibrator_no_face(self):
        cal = gaze.GazeCalibrator(validate=False)
        cal.start(0.0)
        t, result = 0.0, None
        while result is None and t < 120:
            t += 1 / 30
            msg = cal.update(None, 0.0, t)
            if msg and msg.get("done"):
                result = msg
        self.assertFalse(result["ok"])

    def test_confidence_blink_and_pose(self):
        f = synth(0.5, 0.5, random.Random(3), noise=0)
        f["disagree"], f["eye_px"] = 0.0, 20.0
        self.assertGreater(gaze.frame_confidence(f)[0], 0.8)
        blink = dict(f, open=0.08)
        self.assertEqual(gaze.frame_confidence(blink)[0], 0.0)
        stats = {"mean": {k: f[k] for k in gaze.POSE_KEYS},
                 "std": {"yaw": .04, "pitch": .04, "face_x": .05, "face_y": .05, "face_scale": .01}}
        moved = dict(f, face_x=f["face_x"] + 0.4, yaw=f["yaw"] + 0.2)
        self.assertLess(gaze.frame_confidence(moved, stats)[0], gaze.frame_confidence(f, stats)[0])
        self.assertEqual(gaze.frame_confidence(None)[0], 0.0)

    def test_one_euro_smooths_but_follows(self):
        rng = random.Random(4)
        flt = gaze.OneEuro()
        noisy = [0.5 + rng.gauss(0, 0.03) for _ in range(60)]
        out = [flt(v, i / 30) for i, v in enumerate(noisy)]
        self.assertLess(np.std(out[10:]), np.std(noisy[10:]) * 0.6)
        for i in range(60, 120):                    # a saccade to 0.9
            last = flt(0.9, i / 30)
        self.assertAlmostEqual(last, 0.9, delta=0.02)


@unittest.skipUnless(os.environ.get("AYATLA_FACE_TEST", "1") == "1", "face test disabled")
class FaceMeshTests(unittest.TestCase):
    """Runs Face Mesh + iris on a real photograph (scikit-image's 'astronaut',
    public domain) if mediapipe and scikit-image are installed."""

    def test_features_from_real_face(self):
        try:
            import mediapipe as mp
            from skimage import data
        except ImportError:
            self.skipTest("mediapipe / scikit-image not installed")
        img = data.astronaut()
        with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, refine_landmarks=True) as fm:
            res = fm.process(img)
        self.assertTrue(res.multi_face_landmarks)
        P = gaze.landmarks_to_pixels(res.multi_face_landmarks[0], img.shape[1], img.shape[0])
        self.assertEqual(P.shape, (478, 2))
        f = gaze.extract_features(P, img.shape[1], img.shape[0])
        self.assertLess(abs(f["h"]), 0.3)            # iris inside the eye
        self.assertGreater(f["open"], 0.12)          # eyes open
        conf, reason = gaze.frame_confidence(f)
        self.assertGreater(conf, 0.3, reason)


    def test_pose_guided_crop_finds_small_face(self):
        """At play distance the face is small; full-frame Face Mesh misses it,
        the Pose-guided crop finds it (the reason for step 0 in gaze.py)."""
        try:
            import cv2
            import mediapipe as mp
            from skimage import data
        except ImportError:
            self.skipTest("mediapipe / scikit-image not installed")
        frame = np.full((720, 1280, 3), 60, np.uint8)
        frame[40:552, 320:832] = data.astronaut()
        with mp.solutions.pose.Pose(static_image_mode=True) as pose:
            pl = pose.process(frame).pose_landmarks
        self.assertIsNotNone(pl)
        box = gaze.face_box_from_pose(pl.landmark, 1280, 720)
        self.assertIsNotNone(box)
        cx, cy, side = box
        x0, y0, side = int(cx - side / 2), int(cy - side / 2), int(side)
        crop = cv2.resize(frame[y0:y0 + side, x0:x0 + side], (gaze.FACE_CROP_PX, gaze.FACE_CROP_PX))
        with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, refine_landmarks=True) as fm:
            self.assertFalse(fm.process(frame).multi_face_landmarks)      # full frame: missed
            res = fm.process(crop)
        self.assertTrue(res.multi_face_landmarks)                         # crop: found
        P = gaze.landmarks_to_pixels(res.multi_face_landmarks[0], side, side, x0, y0)
        self.assertTrue(x0 <= P[468, 0] <= x0 + side and y0 <= P[468, 1] <= y0 + side)


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class ArbiterTests(unittest.TestCase):
    def test_ownership(self):
        a = AdaptationArbiter(Clock())
        self.assertFalse(a.request("emotion", "hud_visibility", {"alpha": .2}))
        self.assertFalse(a.request("gaze", "game_pace", 0.8))
        self.assertTrue(a.request("emotion", "game_pace", 0.8))
        self.assertTrue(a.request("gaze", "hud_visibility", {"alpha": .5}))

    def test_safety_defers_gameplay_changes(self):
        clk = Clock()
        a = AdaptationArbiter(clk)
        self.assertTrue(a.request("gaze", "attention_cue", True, SAFETY, hold=1.0))
        self.assertFalse(a.request("emotion", "game_pace", 0.8))     # deferred
        self.assertIsNone(a.get("game_pace"))
        clk.t = 1.5
        a.tick()
        self.assertEqual(a.get("game_pace"), 0.8)                   # applied afterwards

    def test_priority_and_stability_on_shared_banner(self):
        clk = Clock()
        a = AdaptationArbiter(clk)
        self.assertTrue(a.request("gaze", "banner", "EYES ON ROAD", SAFETY, hold=1.0))
        self.assertFalse(a.request("emotion", "banner", "You got this!", ADAPTIVE, hold=2.0))
        clk.t = 1.2
        self.assertTrue(a.request("emotion", "banner", "You got this!", ADAPTIVE, hold=2.0))
        clk.t = 1.5
        self.assertFalse(a.request("emotion", "banner", "Again!", ADAPTIVE, hold=2.0))  # too soon


class FakeRun:
    def __init__(self, z=None):
        self.lane, self.speed, self.over, self.grace = 1, 20.0, False, 0.0
        self.objs = [] if z is None else [{"k": "obstacle", "lane": 1, "z": z, "dead": False}]


class AdaptationTests(unittest.TestCase):
    def test_zones(self):
        self.assertEqual(classify_zone(0.5, 0.05), "hud_top")
        self.assertEqual(classify_zone(0.5, 0.6), "road")
        self.assertEqual(classify_zone(0.9, 0.8), "live_panel")
        self.assertEqual(classify_zone(0.05, 0.6), "periphery")
        self.assertEqual(classify_zone(1.3, 0.5), "off_screen")

    def run_frames(self, ad, gaze_pt, seconds, run, t0, conf=0.9):
        t = t0
        while t < t0 + seconds:
            t += 1 / 60
            g = None if gaze_pt is None else {"x": gaze_pt[0], "y": gaze_pt[1], "conf": conf, "valid": True}
            ad.update(t, g, run, dt=1 / 60)
        return t

    def test_hud_dims_on_road_and_focuses_on_hud(self):
        ad = GazeAdaptation(AdaptationArbiter(), enabled=True)
        t = self.run_frames(ad, (0.5, 0.6), 2.0, FakeRun(), 0.0)
        self.assertAlmostEqual(ad.hud_alpha, HUD_DIM_ALPHA, delta=0.02)
        t = self.run_frames(ad, (0.1, 0.1), 0.6, FakeRun(), t)
        self.assertAlmostEqual(ad.hud_alpha, 1.0, delta=0.02)
        self.assertEqual(ad.focus_panel, "score")

    def test_low_confidence_keeps_original_ui(self):
        ad = GazeAdaptation(AdaptationArbiter(), enabled=True)
        self.run_frames(ad, (0.5, 0.6), 2.0, FakeRun(), 0.0, conf=0.1)
        self.assertAlmostEqual(ad.hud_alpha, 1.0)
        self.run_frames(ad, (0.1, 0.1), 1.0, FakeRun(z=15), 2.0, conf=0.1)
        self.assertIsNone(ad.cue)

    def test_attention_cue_and_latency(self):
        arb = AdaptationArbiter()
        ad = GazeAdaptation(arb, enabled=True)
        run = FakeRun(z=26)                          # 1.3 s away at 20 m/s
        t = self.run_frames(ad, (0.5, 0.1), 0.5, run, 0.0)   # looking at the HUD
        self.assertIsNotNone(ad.cue)
        self.assertTrue(ad.cue_visible)
        t = self.run_frames(ad, (0.5, 0.6), 0.5, run, t)     # back to the road
        self.assertIsNone(ad.cue)
        ev = ad.events[0]
        self.assertEqual(ev["outcome"], "returned")
        self.assertGreaterEqual(ev["returned"], 0.0)

    def test_baseline_logs_but_does_not_show(self):
        ad = GazeAdaptation(AdaptationArbiter(), enabled=False)
        run = FakeRun(z=26)
        t = self.run_frames(ad, (0.5, 0.1), 0.5, run, 0.0)
        self.assertIsNotNone(ad.cue)
        self.assertFalse(ad.cue_visible)             # counterfactual only
        self.assertAlmostEqual(ad.hud_alpha, 1.0)

    def test_no_cue_without_hazard(self):
        ad = GazeAdaptation(AdaptationArbiter(), enabled=True)
        self.run_frames(ad, (0.5, 0.1), 1.0, FakeRun(z=60), 0.0)   # 3 s away
        self.assertIsNone(ad.cue)


class HeatmapTests(unittest.TestCase):
    def test_density_peak(self):
        s = [{"x": 0.25, "y": 0.75, "conf": 1.0, "valid": True}] * 50
        s += [{"x": 0.8, "y": 0.2, "conf": 0.1, "valid": True}] * 500    # low confidence: ignored
        d = density(s, 60)
        gy, gx = np.unravel_index(np.argmax(d), d.shape)
        self.assertAlmostEqual(gx / d.shape[1], 0.25, delta=0.02)
        self.assertAlmostEqual(gy / d.shape[0], 0.75, delta=0.02)
        self.assertLess(d[int(0.2 * d.shape[0]), int(0.8 * d.shape[1])], 0.01)

    def test_recorder_exports(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = GazeRecorder("P99", "adaptive", Path(tmp))
            rec.set_calibration("fair", 0.11)
            rec.new_run()
            rng = random.Random(5)
            for i in range(300):
                g = {"x": rng.gauss(0.5, 0.1), "y": rng.gauss(0.6, 0.1), "conf": 0.9, "valid": True}
                rec.add(i / 15, "PLAYING", g, classify_zone(g["x"], g["y"]), False, "webcam")
            for i in range(80):
                rec.add(i / 15, "MAIN_MENU", {"x": 0.7, "y": 0.4, "conf": 0.9, "valid": True},
                        "screen", False, "webcam")
            png = rec.export_run(None, {"attention_cues": 0})
            menus = rec.export_contexts({})
            rec.close()
            self.assertTrue(png.exists() and png.stat().st_size > 10000)
            self.assertEqual(len(menus), 1)
            summary = json.loads(Path(str(png).replace("_heatmap.png", "_summary.json")).read_text())
            self.assertEqual(summary["samples"], 300)
            self.assertGreater(summary["zone_shares"]["road"], 0.5)
            csvs = list(Path(tmp).glob("session_*.csv"))
            self.assertEqual(len(csvs), 1)
            with open(csvs[0]) as fh:
                self.assertEqual(sum(1 for _ in fh), 381)    # header + 380 rows
            rec2 = GazeRecorder("P99", "adaptive", Path(tmp))
            rec2.new_run()
            rec2.reset()
            self.assertIsNone(rec2.export_run(None))                 # empty after reset

    def test_zone_shares(self):
        s = [{"valid": True, "conf": 1, "zone": "road"}] * 3 + [{"valid": True, "conf": 1, "zone": "hud_top"}]
        self.assertEqual(zone_shares(s), {"hud_top": 0.25, "road": 0.75})


class HubGazeTests(unittest.TestCase):
    def setUp(self):
        from hub import Hub
        from test_hub import FakeClient
        self.hub = Hub(port=0)
        threading.Thread(target=self.hub.serve_forever, daemon=True).start()
        self.assertTrue(self.hub.ready.wait(3))
        self.vision = FakeClient(self.hub.port, "vision")
        self.game = FakeClient(self.hub.port, "game")
        self.vision.next(); self.game.next()          # initial state

    def tearDown(self):
        self.vision.close(); self.game.close(); self.hub.stop()

    def test_gaze_forwarded_and_commands(self):
        self.vision.send({"type": "gaze", "x": 0.4, "y": 0.5, "conf": 0.8, "valid": True})
        self.assertEqual(self.game.next()["type"], "gaze")
        self.game.send({"type": "gaze_command", "action": "restart"})
        self.assertEqual(self.vision.next(), {"type": "gaze_command", "action": "restart"})

    def test_gaze_calibration_context(self):
        self.vision.send({"type": "gaze_calibration", "phase": "collect", "index": 0})
        time.sleep(0.3)                              # (two sockets: keep the order)
        self.game.send({"type": "context", "value": "GAZE_CALIBRATION"})
        state = self.game.next()                     # progress was dropped: next is the state
        self.assertEqual(state["type"], "state")
        self.assertEqual(state["context"], "GAZE_CALIBRATION")
        self.vision.next()
        self.vision.send({"type": "gaze_calibration", "phase": "collect", "index": 1})
        self.assertEqual(self.game.next()["index"], 1)
        self.game.send({"type": "context", "value": "MAIN_MENU"})
        self.game.next(); self.vision.next()
        self.vision.send({"type": "gaze_calibration", "done": True, "ok": True})
        self.assertTrue(self.game.next()["done"])     # results always delivered


if __name__ == "__main__":
    unittest.main(verbosity=2)

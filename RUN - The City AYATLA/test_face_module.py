"""Tests for Phase IV face identification / expression adaptation.

    python test_face_module.py

Needs no camera and no model files: the decision logic is tested with
synthetic embeddings and probabilities, and the hub/profile wiring with the
same fake clients as test_hub.py. The real models are checked separately with
`python download_models.py --check` and the live checklist in FACE_README.md.
"""
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np

import face_module as fm
from context_manager import ContextManager
from hub import Hub
from test_hub import FakeClient

RNG = np.random.default_rng(7)


def unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def person():
    return unit(RNG.normal(size=128))


def near(base, similarity):
    """A vector with roughly the given cosine similarity to base."""
    noise = unit(RNG.normal(size=128))
    noise = unit(noise - np.dot(noise, base) * base)
    return unit(similarity * base + np.sqrt(1 - similarity ** 2) * noise)


def probs(**kw):
    p = np.zeros(8)
    for k, v in kw.items():
        p[fm.FER_CLASSES.index(k)] = v
    return p / p.sum()


class FaceDBTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "face_db" / "embeddings.json"

    def tearDown(self):
        self.tmp.cleanup()

    def test_roundtrip_stores_only_templates_and_forget_removes(self):
        a = person()
        db = fm.FaceDB(self.path)
        self.assertTrue(db.enroll("user_01", "Anas", [near(a, 0.9) for _ in range(5)]))
        text = self.path.read_text(encoding="utf-8")
        self.assertNotIn("image", text.lower().replace("no images", ""))
        db2 = fm.FaceDB(self.path)
        self.assertEqual(db2.name("user_01"), "Anas")
        self.assertEqual(len(db2.users["user_01"]["vectors"]), 5)
        best = db2.best_scores(near(a, 0.8))
        self.assertEqual(best[0][0], "user_01")
        self.assertGreater(best[0][1], 0.6)
        self.assertTrue(db2.forget("user_01"))
        self.assertEqual(fm.FaceDB(self.path).users, {})

    def test_entries_without_consent_are_ignored(self):
        db = fm.FaceDB(self.path)
        db.enroll("user_01", "Anas", [person()])
        db.users["user_01"]["consent"] = False
        db.save()
        self.assertEqual(fm.FaceDB(self.path).users, {})


class IdentityDeciderTests(unittest.TestCase):
    def run_frames(self, decider, scores, n, t0=0.0):
        out = None
        for i in range(n):
            out = decider.update(scores, t0 + i * fm.ANALYSIS_INTERVAL)
        return out

    def test_enrolled_user_is_recognized_after_votes(self):
        d = fm.IdentityDecider()
        status, user, _ = self.run_frames(d, [("user_01", 0.55), ("user_02", 0.20)], fm.VOTE_NEEDED - 1)
        self.assertEqual(status, "searching")            # not on the first frames
        status, user, _ = self.run_frames(d, [("user_01", 0.55), ("user_02", 0.20)], 1, 1.0)
        self.assertEqual((status, user), ("recognized", "user_01"))

    def test_unenrolled_face_becomes_unknown_not_a_user(self):
        d = fm.IdentityDecider()
        frames = int(fm.UNKNOWN_AFTER / fm.ANALYSIS_INTERVAL) + 2
        status, user, _ = self.run_frames(d, [("user_01", 0.15)], frames)
        self.assertEqual((status, user), ("unknown", None))

    def test_scores_between_thresholds_never_log_in(self):
        d = fm.IdentityDecider()
        status, user, _ = self.run_frames(d, [("user_01", 0.38)], 40)   # 0.363 <= s < 0.40
        self.assertEqual((status, user), ("searching", None))

    def test_two_similar_users_need_a_margin(self):
        d = fm.IdentityDecider()
        status, user, _ = self.run_frames(d, [("user_01", 0.50), ("user_02", 0.48)], 20)
        self.assertIsNone(user)

    def test_face_leaving_resets(self):
        d = fm.IdentityDecider()
        self.run_frames(d, [("user_01", 0.6)], 6)
        status, _, _ = d.update(None, 10.0)
        self.assertEqual(status, "no_face")

    def test_nobody_enrolled_gives_unknown(self):
        d = fm.IdentityDecider()
        frames = int(fm.UNKNOWN_AFTER / fm.ANALYSIS_INTERVAL) + 2
        status, user, _ = self.run_frames(d, [], frames)
        self.assertEqual((status, user), ("unknown", None))


class ExpressionSmootherTests(unittest.TestCase):
    def feed(self, s, p, seconds, t0):
        t = t0
        while t < t0 + seconds:
            s.update(p, t)
            t += fm.ANALYSIS_INTERVAL
        return t

    def test_grouping_sums_to_one(self):
        g = fm.group_probabilities(probs(anger=1, happiness=1, neutral=2))
        self.assertAlmostEqual(sum(g.values()), 1.0)
        self.assertAlmostEqual(g["strained"], 0.25)

    def test_brief_frown_does_not_switch_state(self):
        s = fm.ExpressionSmoother()
        t = self.feed(s, probs(anger=9, neutral=1), 2.0, 0.0)
        self.assertEqual(s.state, "neutral")

    def test_sustained_strain_switches_then_recovers_with_hysteresis(self):
        s = fm.ExpressionSmoother()
        t = self.feed(s, probs(anger=9, neutral=1), 8.0, 0.0)
        self.assertEqual(s.state, "strained")
        t = self.feed(s, probs(neutral=9, anger=1), 3.0, t)
        self.assertEqual(s.state, "strained")          # must stay low for 6 s
        self.feed(s, probs(neutral=9, anger=1), 10.0, t)
        self.assertEqual(s.state, "neutral")

    def test_low_confidence_frames_are_ignored(self):
        s = fm.ExpressionSmoother()
        flat = np.full(8, 1 / 8)                       # top class 0.125 < gate
        self.feed(s, flat, 10.0, 0.0)
        self.assertEqual(s.ema["neutral"], 1.0)
        self.assertEqual(s.state, "neutral")

    def test_positive_state(self):
        s = fm.ExpressionSmoother()
        self.feed(s, probs(happiness=9, neutral=1), 6.0, 0.0)
        self.assertEqual(s.state, "positive")

    def test_missing_face_decays_to_neutral(self):
        s = fm.ExpressionSmoother()
        t = self.feed(s, probs(anger=9, neutral=1), 8.0, 0.0)
        self.feed(s, None, 30.0, t)
        self.assertEqual(s.state, "neutral")


class FrownSignalTests(unittest.TestCase):
    def test_tension_takes_strongest_shape(self):
        t = fm.tension_from_blendshapes({"browDownLeft": 0.7, "browDownRight": 0.5, "mouthFrownLeft": 0.1})
        self.assertAlmostEqual(t, 0.6)

    def test_baseline_is_personal(self):
        b = fm.TensionBaseline()
        for _ in range(50):
            b.evidence(0.35)                  # this person's brows rest low
        self.assertAlmostEqual(b.level, 0.35, places=3)
        self.assertEqual(b.evidence(0.40), 0.0)                  # small change: nothing
        self.assertAlmostEqual(b.evidence(0.85), 1.0)            # clear frown: full evidence

    def test_fusion_keeps_fer_smiles_and_adds_frowns(self):
        smile = probs(happiness=9, neutral=1)
        g = fm.fuse_groups(smile, 0.0)
        self.assertGreater(g["positive"], 0.8)
        frown_fer_neutral = probs(neutral=9, sadness=1)          # what FER+ gave for a real frown
        g = fm.fuse_groups(frown_fer_neutral, 0.9)
        self.assertAlmostEqual(g["strained"], 0.9)
        self.assertAlmostEqual(sum(g.values()), 1.0)
        self.assertIsNone(fm.fuse_groups(np.full(8, 1 / 8), None))   # unsure FER, no blendshapes

    def test_sustained_frown_evidence_switches_state(self):
        s = fm.ExpressionSmoother()
        t = 0.0
        while t < 8:
            s.update_groups(fm.fuse_groups(probs(neutral=9, sadness=1), 0.9), t)
            t += fm.ANALYSIS_INTERVAL
        self.assertEqual(s.state, "strained")


class EnrollmentTests(unittest.TestCase):
    def test_quality_checks_and_completion(self):
        e = fm.EnrollmentSession("user_03", "Player 3", 0.0)
        self.assertFalse(e.offer(person(), 120, 100, 2, 0.1))      # two faces
        self.assertFalse(e.offer(person(), 50, 100, 1, 0.2))       # too far
        self.assertFalse(e.offer(person(), 120, 5, 1, 0.3))        # blurred
        t = 1.0
        while not e.done():
            e.offer(person(), 120, 100, 1, t)
            t += fm.ENROLL_MIN_GAP
        self.assertEqual(len(e.vectors), fm.ENROLL_SAMPLES)
        self.assertFalse(e.timed_out(t))
        self.assertTrue(e.timed_out(fm.ENROLL_TIMEOUT + 1))


class AnalyzerWithoutModelsTests(unittest.TestCase):
    def test_missing_models_disable_cleanly(self):
        with tempfile.TemporaryDirectory() as d:
            a = fm.FaceAnalyzer(model_dir=Path(d), db_path=Path(d) / "db.json")
            self.assertFalse(a.identity_enabled)
            self.assertFalse(a.expression_enabled)
            self.assertTrue(a.problems)
            self.assertEqual(a.process(np.zeros((720, 1280, 3), np.uint8), 0.0, "PLAYER_MODE"), [])
            self.assertEqual(a.disabled_status()["status"], "disabled")
            self.assertEqual(a.start_enrollment("user_09", "X", 0.0)[0]["action"], "error")


class _StubDetector:
    def __init__(self, faces):
        self.faces = faces
    def setInputSize(self, size):
        self.size = size
    def detect(self, img):
        return 1, self.faces


class _StubRecognizer:
    def __init__(self, vec):
        self.vec = vec
    def alignCrop(self, frame, face):
        return np.random.default_rng(1).integers(0, 255, (112, 112, 3), dtype=np.uint8)
    def feature(self, crop):
        return self.vec.reshape(1, 128)


class _StubFER:
    def __init__(self, logits):
        self.logits = np.asarray(logits, dtype=np.float32).reshape(1, 8)
    def setInput(self, blob):
        assert blob.shape == (1, 1, 64, 64)
    def forward(self):
        return self.logits


class AnalyzerPipelineTests(unittest.TestCase):
    """process() end to end with stub models (the real ONNX files are not in git)."""

    def make(self, tmp, vec, logits):
        a = fm.FaceAnalyzer(model_dir=Path(tmp), db_path=Path(tmp) / "db.json")
        face = np.array([[400, 200, 160, 160] + [0] * 10 + [0.98]], dtype=np.float32)
        a.detector, a.recognizer, a.fer = _StubDetector(face * fm.DETECT_SCALE), _StubRecognizer(vec), _StubFER(logits)
        a.problems.clear()
        return a

    def test_enrol_then_recognize_then_expression(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        me = person()
        with tempfile.TemporaryDirectory() as d:
            a = self.make(d, me, [0, 0, 0, 0, 9, 0, 0, 0])          # strong "anger" logits
            self.assertEqual(a.start_enrollment("user_05", "Lina", 0.0)[0]["action"], "progress")
            t, done = 0.0, None
            while t < 10 and not done:
                t += fm.ANALYSIS_INTERVAL + 0.01
                for m in a.process(frame, t, "FACE_ENROLL"):
                    if m["type"] == "face_enroll" and m["action"] == "done":
                        done = m
            self.assertIsNotNone(done)
            self.assertIn("user_05", fm.FaceDB(Path(d) / "db.json").users)
            status = None
            for _ in range(10):
                t += fm.ANALYSIS_INTERVAL + 0.01
                for m in a.process(frame, t, "PLAYER_MODE"):
                    if m["type"] == "face_status":
                        status = m
            self.assertEqual((status["status"], status["user"], status["name"]), ("recognized", "user_05", "Lina"))
            self.assertAlmostEqual(a.last_face[2], 160, places=3)   # scaled back to frame pixels
            states = []
            for _ in range(40):
                t += fm.ANALYSIS_INTERVAL + 0.01
                states += [m["state"] for m in a.process(frame, t, "PLAYING") if m["type"] == "expression"]
            self.assertEqual(states[0], "neutral")
            self.assertEqual(states[-1], "strained")
            a.draw(frame)                                           # debug overlay runs

    def test_stranger_is_unknown(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        with tempfile.TemporaryDirectory() as d:
            a = self.make(d, person(), [9, 0, 0, 0, 0, 0, 0, 0])
            a.db.enroll("user_01", "Anas", [person() for _ in range(5)])
            t, last = 0.0, None
            for _ in range(25):
                t += fm.ANALYSIS_INTERVAL + 0.01
                for m in a.process(frame, t, "PLAYER_MODE"):
                    last = m
            self.assertEqual((last["status"], last["user"]), ("unknown", None))


class ProfileTests(unittest.TestCase):
    def test_face_and_bluetooth_load_the_same_profile(self):
        cm = ContextManager()
        bt = cm.get_profile({"mode": "bluetooth", "user": "user_01"})
        face = cm.get_profile({"mode": "face", "user": "user_01"})
        self.assertIs(bt, face)
        self.assertEqual(cm.profile_id({"mode": "guest", "user": "user_01"}), "guest")

    def test_face_enroll_screen_exists(self):
        cm = ContextManager()
        c = cm.get_screen_content({"context": "FACE_ENROLL", "mode": "guest"})
        self.assertEqual(cm.resolve_action({"context": "FACE_ENROLL"}, "ok_sign"), "face_enroll_consent")
        self.assertEqual(cm.resolve_action({"context": "PLAYER_MODE"}, "fingers_4"), "goto:FACE_ENROLL")
        self.assertTrue(c["consent"])


class HubFaceMessageTests(unittest.TestCase):
    def setUp(self):
        self.hub = Hub(port=0)
        threading.Thread(target=self.hub.serve_forever, daemon=True).start()
        self.assertTrue(self.hub.ready.wait(3))
        self.clients = [FakeClient(self.hub.port, r) for r in ("vision", "bluetooth", "game")]
        for c in self.clients:
            c.next()                                   # initial state
        self.vision, self.bluetooth, self.game = self.clients

    def tearDown(self):
        for c in self.clients:
            c.close()
        self.hub.stop()

    def test_face_status_and_expression_are_forwarded(self):
        msg = {"type": "face_status", "status": "recognized", "user": "user_01",
               "name": "Anas", "score": 0.6, "repeat": False}
        self.vision.send(msg)
        self.assertEqual(self.game.next(), msg)
        expr = {"type": "expression", "state": "strained", "smoothed": {}, "confidence": 0.7, "repeat": False}
        self.vision.send(expr)
        self.assertEqual(self.game.next(), expr)

    def test_enroll_command_reaches_vision(self):
        cmd = {"type": "face_enroll", "action": "start", "user": "user_03", "name": "Player 3"}
        self.game.send(cmd)
        self.assertEqual(self.vision.next(), cmd)

    def test_face_mode_then_user_sets_state(self):
        self.game.send({"type": "mode", "value": "face"})
        self.assertEqual(self.vision.next(), {"type": "mode", "value": "face"})
        self.assertEqual(self.vision.next()["mode"], "face")
        self.game.send({"type": "user", "id": "user_01"})
        self.assertEqual(self.vision.next(), {"type": "user", "id": "user_01"})
        state = self.vision.next()
        self.assertEqual((state["mode"], state["user"]), ("face", "user_01"))

    def test_ar_role_is_accepted(self):
        u = FakeClient(self.hub.port, "ar")         # Lydia's Unity AR companion
        self.clients.append(u)
        self.assertEqual(u.next()["type"], "state")


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""Cross-feature integration tests (Phase IV): Tiko + Ahmed + Lydia together.

    python -B -m unittest -v test_integration

1. Ahmed's greeting CRUD works for a FACE-identified player (not only Bluetooth),
   and two face players stay isolated.
2. Lydia's run_state feed is emitted while playing, and carries no face data.
3. Ahmed's tracking-loss freeze and Tiko's assist mode do not interfere.
4. End to end with real processes: hub.py + game.py (separate process, temp copy
   of the game folder) + a stand-in vision client + a stand-in Unity "ar" client.
No camera, no Bluetooth, no Unity needed; real player profiles are never touched.
"""
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

import pygame

import game
import test_context_greeting as ahmed            # Ahmed's fixture (temporary profiles)
from common import recv_msgs, send_msg

GAME_DIR = Path(__file__).resolve().parent


class FacePlayerTests(ahmed.ProfileFixture):
    """Ahmed's temporary-profile fixture + a real Game on a dummy display."""

    def setUp(self):
        super().setUp()
        self.addCleanup(pygame.quit)
        self.addCleanup(game.Fonts.cache.clear)
        with patch("game.ContextManager", return_value=self.cm):
            self.app = game.Game(SimpleNamespace(no_hub=True, keys=False, host="127.0.0.1", port=5000))
        self.app.send = Mock()
        log = patch("game.ADAPT_LOG", str(self.content_dir / "adaptation.csv"))   # never the real log
        log.start()
        self.addCleanup(log.stop)
        self.face_alex = dict(self.alex, mode="face")
        self.face_sam = dict(self.sam, mode="face")

    def enter(self, state, context):
        self.app.handle_message({"type": "state", **state, "context": context})
        self.app.ctx_entered = 0

    def gesture(self, name):
        self.app.handle_message({"type": "gesture", "name": name, "repeat": False})

    def focus_greeting(self):
        for expected in (3, 4, 5):
            self.gesture("fingers_4")
            self.assertEqual(self.app.focus, expected)

    def sent(self, kind):
        return [c.args[0] for c in self.app.send.call_args_list if c.args and c.args[0].get("type") == kind]

    def test_greeting_crud_for_face_player(self):
        self.enter(self.face_alex, "SETTINGS")
        self.focus_greeting()                      # greeting row is offered to face players
        self.gesture("zone_right")
        self.gesture("ok_sign")
        self.assertEqual(self.app.toast["title"], "Greeting created")
        self.enter(self.face_alex, "MAIN_MENU")
        self.assertEqual(self.app.content["subtitle"], "Ready for another run, Alex?")
        # Bluetooth and face load the SAME profile: same greeting either way
        self.assertEqual(self.cm.get_screen_content(self.alex)["subtitle"], "Ready for another run, Alex?")
        # another face player is isolated: Sam keeps the normal contextual greeting
        self.enter(self.face_sam, "MAIN_MENU")
        self.assertEqual(self.app.content["subtitle"], "Welcome back, Sam. Your best: 0.")
        self.assertIsNone(self.cm.get_main_menu_greeting(self.face_sam))
        # delete
        self.enter(self.face_alex, "SETTINGS")
        self.focus_greeting()
        self.gesture("zone_left")                  # back to Default (remove override)
        self.gesture("ok_sign")
        self.assertEqual(self.app.toast["title"], "Greeting deleted")
        self.assertIsNone(self.cm.get_main_menu_greeting(self.face_alex))

    def test_run_state_feed_while_playing_has_no_face_data(self):
        self.enter(self.face_alex, "PLAYING")
        self.app.run.grace = 0
        for _ in range(5):
            self.app.update(0.05)
            time.sleep(0.03)
        feeds = self.sent("run_state")
        self.assertTrue(feeds, "game must feed the AR companion while playing")
        data = feeds[-1]["data"]
        self.assertIn("lane", data)
        self.assertFalse({"user", "name", "face", "expression"} & set(data))

    def test_tracking_loss_freezes_assist_and_recovery_keeps_it(self):
        self.enter(self.face_alex, "PLAYING")
        run = self.app.run
        run.grace = 0
        self.app.handle_message({"type": "expression", "state": "strained", "confidence": 0.8})
        self.app.update(0.1)
        self.assertTrue(self.app.assist_on)
        self.assertEqual(run.assist_target, 1.0)
        level, dist = run.assist_level, run.dist
        self.enter(self.face_alex, "TRACKING_LOST")           # Ahmed's context awareness
        self.app.handle_message({"type": "expression", "state": "neutral", "confidence": 0.8})
        self.app.update(1.0)
        self.assertEqual((run.dist, run.assist_level), (dist, level))   # everything frozen
        self.assertTrue(self.app.assist_on)                    # no adaptation while not playing
        self.enter(self.face_alex, "PLAYING")
        self.assertIs(self.app.run, run)                       # same run resumes


class EndToEndTests(unittest.TestCase):
    """hub + game as real processes, with stand-in vision and AR clients."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name) / "game"
        shutil.copytree(GAME_DIR, self.dir, ignore=shutil.ignore_patterns(
            ".venv", "__pycache__", "logs", "face_db", "models", "*.pyc"))
        (self.dir / "logs").mkdir()
        self.port = self.free_port()
        common = (self.dir / "common.py").read_text(encoding="utf-8")
        (self.dir / "common.py").write_text(common.replace("PORT = 5000", f"PORT = {self.port}"), encoding="utf-8")
        env = dict(os.environ, SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy")
        self.procs = []
        self.procs.append(subprocess.Popen([sys.executable, "-B", "hub.py"], cwd=self.dir, env=env,
                                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        self.wait_port()
        self.procs.append(subprocess.Popen([sys.executable, "-B", "game.py", "--keys", "--port", str(self.port)], cwd=self.dir, env=env,
                                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        self.addCleanup(self.stop)

    @staticmethod
    def free_port():
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        return port

    def wait_port(self):
        end = time.time() + 10
        while time.time() < end:
            try:
                socket.create_connection(("127.0.0.1", self.port), timeout=0.3).close()
                return
            except OSError:
                time.sleep(0.2)
        self.fail("hub did not start")

    def stop(self):
        for p in reversed(self.procs):
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(5)
                except subprocess.TimeoutExpired:
                    p.kill()

    def client(self, role):
        s = socket.create_connection(("127.0.0.1", self.port), timeout=5)
        send_msg(s, {"type": "hello", "role": role})
        box = []
        threading.Thread(target=lambda: [box.append(m) for m in recv_msgs(s)], daemon=True).start()
        self.addCleanup(s.close)
        return s, box

    def wait_for(self, box, pred, timeout=15):
        end = time.time() + timeout
        while time.time() < end:
            for m in list(box):
                if pred(m):
                    return m
            time.sleep(0.1)
        return None

    def test_face_login_to_live_ar_feed(self):
        vision, vbox = self.client("vision")
        ar, abox = self.client("ar")
        # game process connects and puts the system into calibration
        self.assertIsNotNone(self.wait_for(vbox, lambda m: m.get("type") == "state" and m.get("context")))
        # like the real vision process, keep reporting calibration until the game moves on
        main_menu = None
        end = time.time() + 30
        while main_menu is None and time.time() < end:
            send_msg(vision, {"type": "calibration", "camera": True, "body": True, "hands": True,
                              "progress": 1.0, "seconds_left": 0.0, "done": True})
            main_menu = self.wait_for(vbox, lambda m: m.get("type") == "state" and m.get("context") == "MAIN_MENU", 0.5)
        self.assertIsNotNone(main_menu, "game did not reach MAIN_MENU")
        # Main Menu -> Player Mode by gestures (1 finger, OK)
        for g in ("fingers_1", "ok_sign"):
            time.sleep(0.8)
            send_msg(vision, {"type": "gesture", "name": g, "score": 1.0, "repeat": False})
        self.assertIsNotNone(self.wait_for(vbox, lambda m: m.get("type") == "state" and m.get("context") == "PLAYER_MODE"),
                             "gestures did not reach PLAYER_MODE")
        # face recognised -> OK -> logged in as that player and playing
        send_msg(vision, {"type": "face_status", "status": "recognized", "user": "user_88",
                          "name": "Test Face", "score": 0.8, "repeat": False})
        time.sleep(0.8)
        send_msg(vision, {"type": "gesture", "name": "ok_sign", "score": 1.0, "repeat": False})
        st = self.wait_for(vbox, lambda m: m.get("type") == "state" and m.get("mode") == "face"
                           and m.get("user") == "user_88" and m.get("context") == "PLAYING")
        self.assertIsNotNone(st, "face login did not reach PLAYING as user_88")
        # Lydia's AR client receives the live run snapshot
        feed = self.wait_for(abox, lambda m: m.get("type") == "run_state")
        self.assertIsNotNone(feed, "AR client got no run_state")
        self.assertIn("lanes", feed["data"])
        # Tiko's expression message reaches the game without breaking anything
        send_msg(vision, {"type": "expression", "state": "strained", "confidence": 0.8,
                          "smoothed": {}, "repeat": False})
        time.sleep(1.0)
        self.assertIsNone(self.procs[1].poll(), "game process crashed")
        self.assertTrue((self.dir / "content" / "profiles" / "user_88.json").exists(),
                        "face player's profile was not created")


class YoloToDollarOneTests(unittest.TestCase):
    """Anas's per-frame `objects` messages drive Youssef's $1 object recognizer."""

    def test_objects_message_is_converted_and_person_is_ignored(self):
        import action_recognizer as ar
        msg = {"type": "objects", "timestamp": 100.0, "objects": [
            {"track_id": 3, "class_name": "bottle", "confidence": 0.9, "cx_norm": 0.4, "cy_norm": 0.5},
            {"track_id": 1, "class_name": "person", "confidence": 0.95, "cx_norm": 0.5, "cy_norm": 0.5}]}
        out = ar.objects_to_object_track(msg)
        self.assertEqual(out["type"], "object_track")
        self.assertEqual([t["track_id"] for t in out["tracks"]], [3])
        self.assertIsNone(ar.objects_to_object_track(
            {"type": "objects", "objects": [msg["objects"][1]]}))

    def test_bottle_swipe_left_from_yolo_frames_is_recognised(self):
        import action_recognizer as ar
        from dollar1_recognizer import ObjectTrajectoryTracker, build_default_object_recognizer
        tracker = ObjectTrajectoryTracker(recognizer=build_default_object_recognizer())
        results, t = [], 1000.0
        for i in range(30):                         # a bottle moved right -> left in ~1 s
            t += 1 / 30
            frame = {"type": "objects", "timestamp": t, "objects": [
                {"track_id": 7, "class_name": "bottle", "confidence": 0.9,
                 "cx_norm": 0.8 - 0.02 * i, "cy_norm": 0.5 + 0.002 * (i % 3)}]}
            results += tracker.ingest_message(ar.objects_to_object_track(frame))
        for _ in range(20):                         # then held still: the stroke ends
            t += 1 / 30
            frame = {"type": "objects", "timestamp": t, "objects": [
                {"track_id": 7, "class_name": "bottle", "confidence": 0.9,
                 "cx_norm": 0.22, "cy_norm": 0.5}]}
            results += tracker.ingest_message(ar.objects_to_object_track(frame))
        results += tracker.flush_stale(now=t + 5)
        accepted = [r for r in results if r.accepted]
        self.assertTrue(accepted, [ (r.action, r.score) for r in results])
        self.assertEqual(accepted[0].action, "obj_swipe_left")
        self.assertEqual(accepted[0].object_label, "bottle")


if __name__ == "__main__":
    unittest.main(verbosity=2)

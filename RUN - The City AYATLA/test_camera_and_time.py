"""Camera selection (start-up picker list + Settings row) and the day/night cycle."""
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

import pygame

import game
import time_of_day as tod
from context_manager import ContextManager


class TimeOfDayTests(unittest.TestCase):
    def test_phases_follow_the_clock(self):
        expected = {3.0: "night", 5.5: "dawn", 9.0: "morning", 12.0: "afternoon",
                    16.99: "afternoon", 17.0: "evening", 20.9: "evening", 21.0: "night", 23.9: "night"}
        for hour, key in expected.items():
            self.assertEqual(tod.phase(hour)["key"], key, hour)

    def test_parse_and_format_clock(self):
        self.assertEqual(tod.parse_clock("21:30"), 21.5)
        self.assertEqual(tod.parse_clock("7"), 7.0)
        self.assertEqual(tod.clock_text(21.5), "21:30")
        for bad in ("25:00", "12:60", "noon", "1:2:3"):
            with self.assertRaises(ValueError):
                tod.parse_clock(bad)

    def test_sun_by_day_moon_and_stars_by_night(self):
        night_top, night_horizon = (10, 10, 20), (30, 30, 60)
        noon = tod.sky(12.5, night_top, night_horizon)
        self.assertIsNotNone(noon["sun"])
        self.assertIsNone(noon["moon"])
        self.assertEqual(noon["stars"], 0.0)
        self.assertGreater(noon["light"], 0.9)
        midnight = tod.sky(0.0, night_top, night_horizon)
        self.assertIsNone(midnight["sun"])
        self.assertIsNotNone(midnight["moon"])
        self.assertEqual(midnight["top"], night_top)       # night keeps the player's theme
        self.assertEqual(midnight["stars"], 1.0)
        for hour in [h / 4 for h in range(96)]:            # every colour is valid all day
            s = tod.sky(hour, night_top, night_horizon)
            for col in (s["top"], s["horizon"]):
                self.assertTrue(all(0 <= c <= 255 for c in col), (hour, col))


class TwoThumbsToggleTests(unittest.TestCase):
    """Both thumbs up toggles the lean debug view (vision.py)."""

    class FakeHands:
        def __init__(self, n):
            self.multi_hand_landmarks = [object()] * n
            self.multi_handedness = [SimpleNamespace(classification=[SimpleNamespace(label=l)])
                                     for l in ("Left", "Right")[:n]]

    def setUp(self):
        import vision
        self.vision = vision
        self.toggle = vision.TwoThumbsToggle()
        self.signs = []
        patcher = patch.object(vision, "classify_hand_sign",
                               side_effect=lambda *a: (self.signs.pop(0), None, None, None))
        patcher.start()
        self.addCleanup(patcher.stop)

    def step(self, n_hands, sign, now):
        self.signs = [sign] * n_hands
        return self.toggle.update(self.FakeHands(n_hands), None, 1.0, now)

    def test_fires_once_after_the_hold_and_needs_both_hands(self):
        self.assertFalse(self.step(1, "thumbs_up", 0.0))          # one thumb = pause, not the toggle
        self.assertFalse(self.step(2, "open_palm", 0.1))
        fired = [self.step(2, "thumbs_up", 1.0 + i * 0.1) for i in range(10)]
        self.assertEqual(fired.count(True), 1)                    # held for a second: still only once
        self.assertFalse(any(fired[:4]))                          # not before the 0.35 s hold
        self.assertTrue(fired[4])

    def test_rearms_after_release_and_suppresses_single_thumbs_up_meanwhile(self):
        for i in range(5):
            self.step(2, "thumbs_up", i * 0.1)
        self.assertTrue(self.toggle.suppressing(0.5))             # no "pause" from this gesture
        self.assertFalse(self.toggle.suppressing(2.0))
        self.step(0, None, 1.0)
        self.step(0, None, 1.5)                                   # released long enough
        fired = [self.step(2, "thumbs_up", 3.0 + i * 0.1) for i in range(5)]
        self.assertEqual(fired.count(True), 1)                    # toggles back

    def test_lean_view_draws_only_the_two_lane_lines_and_the_squat_line(self):
        import numpy as np
        frame = np.zeros((300, 600, 3), np.uint8)
        self.vision.draw_lean_lines(frame, self.vision.SquatLine())
        row = int(self.vision.SQUAT_LINE * 300)
        self.assertTrue((frame[10, 199:202] == (255, 140, 140)).all(axis=1).any())   # blue lane line
        self.assertTrue((frame[10, 399:402] == (255, 140, 140)).all(axis=1).any())
        self.assertTrue((frame[row, 50] == (166, 225, 92)).all())                    # green line
        drawn = int((frame.sum(axis=2) > 0).sum())
        self.assertLess(drawn, 2 * 300 * 3 + 600 * 3 + 50)        # nothing else on the picture


class CameraSettingTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.content_dir = Path(directory.name) / "content"
        self.content_dir.mkdir()
        source = Path(__file__).resolve().parent / "content"
        for name in ("screens.json", "guest.json", "gameplay.json"):
            shutil.copyfile(source / name, self.content_dir / name)
        (self.content_dir / "cameras.json").write_text(json.dumps({"selected": 2, "cameras": [
            {"index": 0, "label": "Camera 1", "width": 640, "height": 480},
            {"index": 2, "label": "Camera 3", "width": 1280, "height": 720}]}), encoding="utf-8")
        self.cm = ContextManager(self.content_dir)
        self.cm.create_profile("test_alex", "Alex")
        self.alex = {"mode": "bluetooth", "user": "test_alex"}
        self.addCleanup(pygame.quit)
        self.addCleanup(game.Fonts.cache.clear)
        with patch("game.ContextManager", return_value=self.cm):
            self.app = game.Game(SimpleNamespace(no_hub=True, keys=False, host="127.0.0.1", port=5000))
        self.app.send = Mock()

    def state(self, context, **extra):
        self.app.handle_message({"type": "state", **self.alex, "context": context, **extra})
        self.app.ctx_entered = 0

    def gesture(self, name):
        self.app.handle_message({"type": "gesture", "name": name, "repeat": False})

    def test_settings_row_cycles_the_cameras_that_were_found(self):
        self.state("SETTINGS")
        self.gesture("fingers_4")                      # Camera selection row
        self.gesture("zone_right")
        self.assertEqual(self.app.draft["camera_index"], 2)   # skips the missing index 1
        option = self.app.content["options"][self.app.focus]
        self.assertEqual(self.app.fmt_setting(option, None), "Camera 3")
        self.gesture("zone_right")
        self.assertEqual(self.app.draft["camera_index"], 0)
        self.gesture("zone_left")
        self.gesture("ok_sign")
        self.assertEqual(self.app.active_settings["camera_index"], 2)
        sent = self.app.send.call_args[0][0]
        self.assertEqual(sent["type"], "settings")
        self.assertEqual(sent["camera_index"], 2)              # vision is told to switch

    def test_camera_from_the_hub_survives_profile_login(self):
        self.state("MAIN_MENU", settings={"camera_index": 2})
        self.assertEqual(self.app.active_settings["camera_index"], 2)
        self.app.handle_message({"type": "state", "mode": "guest", "user": None, "context": "MAIN_MENU"})
        self.assertEqual(self.app.active_settings["camera_index"], 2)
        self.state("SETTINGS")
        option = next(o for o in self.app.content["options"] if o["key"] == "camera")
        self.assertEqual(self.app.fmt_setting(option, None), "Camera 3")

    def test_camera_view_shows_preview_and_respects_the_setting(self):
        import cv2
        import numpy as np
        import vision
        frame = np.full((480, 640, 3), 120, np.uint8)
        msg = vision.camera_preview_message(frame)
        self.assertEqual((msg["type"], msg["w"], msg["h"]), ("camera_preview", 320, 240))
        self.app.handle_message(msg)
        self.assertEqual(self.app.camera_image().get_size(), (320, 240))
        self.assertTrue(self.app.active_settings["camera_view"])     # on by default
        self.app.run = game.Run(self.app.gp)
        view = pygame.Rect(0, 0, 320, 180)
        with patch.object(game, "blocky_figure") as figure:
            self.app.draw_camera_view(self.app.canvas, view, self.app.run)
            figure.assert_not_called()
            self.app.active_settings["camera_view"] = False           # Settings toggle off
            self.app.draw_camera_view(self.app.canvas, view, self.app.run)
            figure.assert_called_once()
        self.app.cam_preview["at"] -= 5                               # vision stopped sending
        self.assertIsNone(self.app.camera_image())
        self.app.handle_message({"type": "camera_preview", "jpg": "not base64!"})
        self.assertIsNone(self.app.camera_image())

    def test_f6_previews_each_phase_then_returns_to_the_clock(self):
        seen = []
        for _ in tod.PREVIEW_HOURS:
            self.app.cycle_time_preview()
            seen.append(tod.phase(self.app.day_hour())["key"])
        self.assertEqual(seen, ["dawn", "morning", "afternoon", "evening", "night"])
        self.app.cycle_time_preview()
        self.assertEqual(self.app.preview_step, -1)


if __name__ == "__main__":
    unittest.main()

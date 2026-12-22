"""Saved progress, expression messages and the object-circle power-up (temporary profiles only)."""
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import game
import pygame
from context_manager import ContextManager
from test_context_greeting import ProfileFixture


class ProgressTests(ProfileFixture):
    def test_runs_and_distance_are_remembered_after_restart(self):
        self.cm.record_run(self.alex, 120, 0.8, 5, "2026-12-22 10:00")
        self.cm.record_run(self.alex, 300, 1.5, 7, "2026-12-22 10:10")
        restarted = ContextManager(self.content_dir)
        p = restarted.get_progress(self.alex)
        self.assertEqual(p["runs_played"], 2)
        self.assertAlmostEqual(p["total_km"], 2.3)
        self.assertEqual(p["total_coins"], 12)
        self.assertEqual(p["last_played"], "2026-12-22 10:10")
        self.assertEqual(restarted.get_progress(self.sam)["runs_played"], 0)   # per player

    def test_guide_step_is_stored_once(self):
        self.assertTrue(self.cm.record_guide_step(self.alex, "jump"))
        self.assertFalse(self.cm.record_guide_step(self.alex, "jump"))
        self.assertEqual(ContextManager(self.content_dir).get_progress(self.alex)["guide_done"], ["jump"])

    def test_guest_stores_nothing(self):
        before = sorted(p.name for p in (self.content_dir / "profiles").glob("*.json"))
        self.assertIsNone(self.cm.record_run(self.guest, 50, 0.2, 1))
        self.assertFalse(self.cm.record_guide_step(self.guest, "jump"))
        self.assertEqual(self.cm.get_progress(self.guest)["runs_played"], 0)
        self.assertEqual(sorted(p.name for p in (self.content_dir / "profiles").glob("*.json")), before)

    def test_progress_does_not_disturb_settings(self):
        settings = self.cm.get_settings(self.alex)
        self.cm.record_run(self.alex, 10, 0.1, 0)
        self.assertEqual(self.cm.get_settings(self.alex), settings)


class GameBehaviourTests(ProfileFixture):
    def setUp(self):
        super().setUp()
        self.addCleanup(pygame.quit)
        self.addCleanup(game.Fonts.cache.clear)
        with patch("game.ContextManager", return_value=self.cm):
            self.app = game.Game(SimpleNamespace(no_hub=True, keys=False, host="127.0.0.1", port=5000))
        self.app.send = Mock()
        self.app.on_gesture = Mock()
        self.app.log_adapt = Mock()

    def action(self, name, **extra):
        m = {"type": "action", "source": "object", "name": name, "score": 0.9, "accepted": True}
        m.update(extra)
        self.app.handle_message(m)

    def test_object_circle_either_way_uses_the_power_up(self):
        self.app.context = "PLAYING"
        self.action("obj_circle_cw")
        self.action("obj_circle_ccw")
        self.assertEqual(self.app.on_gesture.call_count, 2)
        self.app.on_gesture.assert_called_with("object_power_up", False)

    def test_other_object_movements_and_screens_do_nothing(self):
        self.app.context = "PLAYING"
        for name in ("obj_swipe_left", "obj_swipe_up", "obj_zigzag", "obj_check"):
            self.action(name)
        self.action("obj_circle_cw", accepted=False)
        self.action("circle_cw", source="skeleton")           # a hand movement is telemetry only
        self.app.context = "MAIN_MENU"
        self.action("obj_circle_cw")
        self.app.on_gesture.assert_not_called()

    def test_motivation_message_follows_the_expression(self):
        now = time.time()
        self.app.update_motivation(now, "neutral")
        self.assertIsNone(self.app.motivation)
        self.app.update_motivation(now, "strained")
        self.assertIn(self.app.motivation["text"], game.MOTIVATION["strained"])
        self.assertGreater(self.app.motivation["until"], now)
        self.app.update_motivation(now + 5, "neutral")                       # calmer again
        self.assertIn(self.app.motivation["text"], game.MOTIVATION["recovered"])
        self.app.update_motivation(now + 10, "positive")
        self.assertIn(self.app.motivation["text"], game.MOTIVATION["positive"])
        before = self.app.motivation
        self.app.update_motivation(now + 11, "positive")                     # no change: no new text
        self.assertIs(self.app.motivation, before)
        self.app.update_motivation(now + 12, "neutral")                      # positive -> neutral: silent
        self.assertIs(self.app.motivation, before)


def fake_hand(points):
    """21 landmarks from {index: (x, y)} (image coordinates, y down)."""
    from types import SimpleNamespace as P
    return P(landmark=[P(x=points[i][0], y=points[i][1]) for i in range(21)])


# Upright right hand, palm to the camera: wrist low, knuckles in a row.
PALM = {0: (0.50, 0.80), 5: (0.45, 0.60), 9: (0.50, 0.58), 13: (0.55, 0.60), 17: (0.60, 0.62)}
CURLED_OTHERS = {10: (0.50, 0.50), 11: (0.50, 0.52), 12: (0.50, 0.56),
                 14: (0.55, 0.52), 15: (0.55, 0.54), 16: (0.55, 0.58),
                 18: (0.60, 0.55), 19: (0.60, 0.57), 20: (0.60, 0.60)}
CLOSED_CIRCLE = {**PALM, **CURLED_OTHERS,
                 1: (0.46, 0.76), 2: (0.41, 0.72), 3: (0.385, 0.66), 4: (0.395, 0.60),     # thumb
                 6: (0.43, 0.52), 7: (0.405, 0.53), 8: (0.40, 0.575)}                      # index bent down
FIST = {**CLOSED_CIRCLE, 3: (0.44, 0.64), 4: (0.52, 0.60), 8: (0.46, 0.62)}               # thumb across
OK_SIGN = {**CLOSED_CIRCLE,
           10: (0.50, 0.48), 11: (0.50, 0.42), 12: (0.50, 0.36),
           14: (0.55, 0.50), 15: (0.55, 0.44), 16: (0.55, 0.38),
           18: (0.60, 0.53), 19: (0.60, 0.48), 20: (0.60, 0.43)}


class ClosedCircleSignTests(unittest.TestCase):
    def setUp(self):
        import vision
        self.vision = vision

    def test_closed_circle_is_recognised(self):
        self.assertEqual(self.vision.hand_pose_name(fake_hand(CLOSED_CIRCLE)), "closed_circle")

    def test_a_fist_with_the_thumb_across_is_not_a_circle(self):
        self.assertNotEqual(self.vision.hand_pose_name(fake_hand(FIST)), "closed_circle")

    def test_ok_sign_with_raised_fingers_stays_ok(self):
        self.assertEqual(self.vision.hand_pose_name(fake_hand(OK_SIGN)), "ok_sign")

    def test_two_circles_need_both_hands_and_a_longer_hold(self):
        toggle = self.vision.TwoCirclesToggle()
        signs = []

        class Hands:
            def __init__(self, n):
                self.multi_hand_landmarks = [object()] * n
                self.multi_handedness = [SimpleNamespace(classification=[SimpleNamespace(label=l)])
                                         for l in ("Left", "Right")[:n]]

        def step(n, sign, now):
            signs[:] = [sign] * n
            return toggle.update(Hands(n), None, 1.0, now)

        with patch.object(self.vision, "classify_hand_sign", side_effect=lambda *a: (signs.pop(0), None, None, None)):
            self.assertFalse(step(1, "closed_circle", 0.0))                  # one hand is not enough
            self.assertFalse(step(2, "thumbs_up", 0.1))                      # the other two-hand sign
            fired = [step(2, "closed_circle", 1.0 + i * 0.1) for i in range(12)]
        self.assertEqual(fired.count(True), 1)
        self.assertFalse(any(fired[:6]))                                     # not before 0.6 s
        self.assertTrue(fired[6])


class HeatmapToggleTests(ProfileFixture):
    def setUp(self):
        super().setUp()
        self.addCleanup(pygame.quit)
        self.addCleanup(game.Fonts.cache.clear)
        with patch("game.ContextManager", return_value=self.cm):
            self.app = game.Game(SimpleNamespace(no_hub=True, keys=False, host="127.0.0.1", port=5000))
        self.app.send = Mock()

    def enter(self, context):
        self.app.handle_message({"type": "state", **self.guest, "context": context})
        self.app.ctx_entered = 0

    def gesture(self, name):
        self.app.handle_message({"type": "gesture", "name": name, "repeat": False})

    def test_two_circles_toggle_the_heatmap_on_the_main_menu(self):
        self.enter("MAIN_MENU")
        self.assertFalse(self.app.show_heatmap)
        self.gesture("two_circles")
        self.assertTrue(self.app.show_heatmap)
        self.gesture("two_circles")
        self.assertFalse(self.app.show_heatmap)

    def test_two_circles_do_nothing_on_other_screens(self):
        for context in ("SETTINGS", "PLAYER_MODE", "GESTURE_GUIDE"):
            self.enter(context)
            self.gesture("two_circles")
            self.assertFalse(self.app.show_heatmap, context)


class GazeCursorTests(HeatmapToggleTests.__base__):
    def setUp(self):
        super().setUp()
        self.addCleanup(pygame.quit)
        self.addCleanup(game.Fonts.cache.clear)
        with patch("game.ContextManager", return_value=self.cm):
            self.app = game.Game(SimpleNamespace(no_hub=True, keys=False, host="127.0.0.1", port=5000))
        self.app.send = Mock()
        self.app.gaze_enabled = True
        self.enter("MAIN_MENU")

    def enter(self, context):
        self.app.handle_message({"type": "state", **self.guest, "context": context})
        self.app.ctx_entered = 0

    def gesture(self, name):
        self.app.handle_message({"type": "gesture", "name": name, "repeat": False})

    def gaze_status(self, calibrated, adapt_ok, available=True):
        self.app.gaze_status.update({"available": available, "calibrated": calibrated,
                                     "adapt_ok": adapt_ok, "t": time.time()})

    def look_at_button(self, index, start, seconds=1.0):
        x0, y0, w, h, step = game.MENU_CARD
        x, y = (x0 + w / 2) / game.LW, (y0 + index * step + h / 2) / game.LH
        t = start
        while t < start + seconds:
            self.app.gaze = {"valid": True, "conf": 1.0, "x": x, "y": y, "t": t}
            self.app.update_gaze_cursor(t)
            t += 1 / 15

    def test_both_hands_two_fingers_toggle_it_on_and_off_when_calibrated(self):
        self.gaze_status(True, True)
        self.gesture("both_two_fingers")
        self.assertTrue(self.app.gaze_cursor)
        self.gesture("both_two_fingers")
        self.assertFalse(self.app.gaze_cursor)

    def test_without_gaze_it_stays_off(self):
        self.gaze_status(False, False, available=False)
        self.gesture("both_two_fingers")
        self.assertFalse(self.app.gaze_cursor)

    def test_uncalibrated_gaze_starts_calibration_then_turns_on(self):
        self.gaze_status(False, False)
        self.app.request = Mock()
        self.gesture("both_two_fingers")
        self.app.request.assert_called_with("GAZE_CALIBRATION")
        self.assertFalse(self.app.gaze_cursor)
        self.gaze_status(True, True)                       # good calibration, back on the menu
        self.app.update_gaze_cursor(time.time())
        self.assertTrue(self.app.gaze_cursor)

    def test_inaccurate_calibration_gives_up_with_a_message(self):
        self.gaze_status(False, False)
        self.app.request = Mock()
        self.gesture("both_two_fingers")
        self.gaze_status(True, False)                      # calibrated but too inaccurate
        self.app.update_gaze_cursor(game.GAZE_CURSOR_WAIT + 1)
        self.assertFalse(self.app.gaze_cursor)
        self.assertFalse(self.app.gaze_cursor_pending)

    def test_looking_at_a_button_highlights_it_and_ok_performs_it(self):
        self.gaze_status(True, True)
        self.gesture("both_two_fingers")
        self.look_at_button(2, 100.0)                     # "Settings"
        self.assertEqual(self.app.focus, 2)
        self.app.request = Mock()
        self.gesture("ok_sign")
        self.app.request.assert_called_with("SETTINGS")

    def test_a_glance_shorter_than_the_dwell_does_not_move_the_highlight(self):
        self.gaze_status(True, True)
        self.gesture("both_two_fingers")
        self.look_at_button(3, 100.0, seconds=game.GAZE_CURSOR_DWELL - 0.15)
        self.assertEqual(self.app.focus, 0)

    def test_gaze_away_from_the_buttons_selects_nothing(self):
        self.assertIsNone(self.app.menu_card_at(300, 500))
        self.assertIsNone(self.app.menu_card_at(1400, 60))
        x0, y0, w, h, step = game.MENU_CARD
        self.assertEqual(self.app.menu_card_at(x0 - 40, y0 + step + h / 2), 1)      # inside the margin

    def test_only_on_the_main_menu(self):
        self.gaze_status(True, True)
        self.enter("SETTINGS")
        self.gesture("both_two_fingers")
        self.assertFalse(self.app.gaze_cursor)

    def test_two_fingers_on_both_hands_vision_toggle(self):
        import vision
        toggle = vision.TwoFingersBothToggle()
        signs = []

        class Hands:
            def __init__(self, n):
                self.multi_hand_landmarks = [object()] * n
                self.multi_handedness = [SimpleNamespace(classification=[SimpleNamespace(label=l)])
                                         for l in ("Left", "Right")[:n]]

        def step(n, sign, now):
            signs[:] = [sign] * n
            return toggle.update(Hands(n), None, 1.0, now)

        with patch.object(vision, "classify_hand_sign", side_effect=lambda *a: (signs.pop(0), None, None, None)):
            self.assertFalse(step(1, "fingers_2", 0.0))
            fired = [step(2, "fingers_2", 1.0 + i * 0.1) for i in range(10)]
        self.assertEqual(fired.count(True), 1)
        self.assertTrue(toggle.suppressing(2.0))             # the single "fingers_2" is held back


if __name__ == "__main__":
    unittest.main()

"""Greeting CRUD and game interaction tests using temporary profile files only."""
import copy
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
from context_manager import ContextManager


class ProfileFixture(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.content_dir = Path(directory.name) / "content"
        self.content_dir.mkdir()
        source = Path(__file__).resolve().parent / "content"
        for name in ("screens.json", "guest.json", "gameplay.json"):
            shutil.copyfile(source / name, self.content_dir / name)
        self.cm = ContextManager(self.content_dir)
        self.cm.create_profile("test_alex", "Alex")
        self.cm.create_profile("test_sam", "Sam")
        self.alex = {"context": "MAIN_MENU", "mode": "bluetooth", "user": "test_alex"}
        self.sam = {"context": "MAIN_MENU", "mode": "bluetooth", "user": "test_sam"}
        self.guest = {"context": "MAIN_MENU", "mode": "guest", "user": None}
        self.default = self.cm.get_screen_content(self.alex)["subtitle"]
        self.welcome = self.cm.main_menu_greeting_styles()["Warm welcome"]
        self.challenge = self.cm.main_menu_greeting_styles()["Score challenge"]

    def profile_path(self, state):
        return self.content_dir / "profiles" / (state["user"] + ".json")

    def stored_profile(self, state):
        return json.loads(self.profile_path(state).read_text(encoding="utf-8"))

    def save_greeting(self, state, template):
        return self.cm.save_settings(state, self.cm.get_settings(state), menu_greeting=template)


class GreetingStorageTests(ProfileFixture):
    def test_create_read_and_restart(self):
        self.assertIsNone(self.cm.get_main_menu_greeting(self.alex))
        self.assertTrue(self.save_greeting(self.alex, self.welcome))
        self.assertEqual(self.stored_profile(self.alex)["screen_overrides"]["MAIN_MENU"]["subtitle"], self.welcome)
        restarted = ContextManager(self.content_dir)
        self.assertEqual(restarted.get_main_menu_greeting(self.alex), self.welcome)
        self.assertEqual(restarted.get_screen_content(self.alex)["subtitle"], "Ready for another run, Alex?")
        playing = dict(self.alex, context="PLAYING")
        self.assertEqual(restarted.get_screen_content(playing)["title"], "")

    def test_update_delete_and_restore_default(self):
        self.assertTrue(self.save_greeting(self.alex, self.welcome))
        self.assertTrue(self.save_greeting(self.alex, self.challenge))
        self.assertEqual(ContextManager(self.content_dir).get_main_menu_greeting(self.alex), self.challenge)
        self.assertTrue(self.save_greeting(self.alex, None))
        self.assertNotIn("screen_overrides", self.stored_profile(self.alex))
        restarted = ContextManager(self.content_dir)
        self.assertIsNone(restarted.get_main_menu_greeting(self.alex))
        self.assertEqual(restarted.get_screen_content(self.alex)["subtitle"], self.default)

    def test_preserves_other_user_and_unrelated_content(self):
        profile = self.cm.get_profile(self.alex)
        profile["screen_overrides"] = {"MAIN_MENU": {"eyebrow": "Custom heading"},
                                       "GAME_OVER": {"status": "Custom result"}}
        profile["gesture_overrides"] = {"GAME_OVER": {"ok_sign": "restart"}}
        profile["extra"] = {"keep": True}
        self.assertTrue(self.cm.save_score(self.alex, 1234)["saved"])
        before = copy.deepcopy(self.stored_profile(self.alex))
        sam_before = self.profile_path(self.sam).read_bytes()
        self.assertTrue(self.save_greeting(self.alex, self.welcome))
        self.assertTrue(self.save_greeting(self.alex, self.challenge))
        self.assertEqual(self.cm.get_screen_content(self.alex)["subtitle"], "Beat your best of 1,234, Alex!")
        self.assertEqual(self.profile_path(self.sam).read_bytes(), sam_before)
        self.assertTrue(self.save_greeting(self.sam, self.welcome))
        self.assertTrue(self.save_greeting(self.alex, None))
        self.assertEqual(self.stored_profile(self.alex), before)
        restarted = ContextManager(self.content_dir)
        self.assertEqual(restarted.get_main_menu_greeting(self.sam), self.welcome)
        self.assertEqual(restarted.get_screen_content(self.alex)["eyebrow"], "Custom heading")

    def test_settings_save_preserves_greeting_and_score(self):
        self.assertTrue(self.save_greeting(self.alex, self.challenge))
        settings = self.cm.get_settings(self.alex)
        settings.update(volume=0.4, camera_index=2, left_handed=True)
        self.assertTrue(self.cm.save_settings(self.alex, settings))
        self.assertTrue(self.cm.save_score(self.alex, 5000)["saved"])
        restarted = ContextManager(self.content_dir)
        self.assertEqual(restarted.get_settings(self.alex), settings)
        self.assertEqual(restarted.get_main_menu_greeting(self.alex), self.challenge)
        self.assertEqual(restarted.get_screen_content(self.alex)["subtitle"], "Beat your best of 5,000, Alex!")

    def test_existing_custom_greeting_survives_unrelated_settings_save(self):
        profile = self.cm.get_profile(self.alex)
        profile["screen_overrides"] = {"MAIN_MENU": {"subtitle": "Welcome, {display_name}!"}}
        self.assertTrue(self.cm.save_settings(self.alex, self.cm.get_settings(self.alex)))
        restarted = ContextManager(self.content_dir)
        self.assertEqual(restarted.get_screen_content(self.alex)["subtitle"], "Welcome, Alex!")

    def test_guest_cannot_create_or_delete_greeting(self):
        guest_path = self.content_dir / "guest.json"
        before = guest_path.read_bytes()
        self.assertFalse(self.save_greeting(self.guest, self.welcome))
        self.assertFalse(self.save_greeting(self.guest, None))
        self.assertIsNone(self.cm.get_main_menu_greeting(self.guest))
        self.assertEqual(guest_path.read_bytes(), before)
        self.assertFalse((self.content_dir / "profiles" / "guest.json").exists())
        self.assertEqual(self.cm.get_screen_content(self.guest)["subtitle"], "An endless city. A different way to move.")

    def test_failed_atomic_write_preserves_disk_and_memory(self):
        self.assertTrue(self.save_greeting(self.alex, self.welcome))
        before = self.profile_path(self.alex).read_bytes()
        old_settings = self.cm.get_settings(self.alex)
        new_settings = dict(old_settings, volume=0.1)
        with patch("context_manager.os.replace", side_effect=OSError("simulated write failure")):
            self.assertFalse(self.cm.save_settings(self.alex, new_settings, menu_greeting=None))
        self.assertEqual(self.profile_path(self.alex).read_bytes(), before)
        self.assertEqual(self.cm.get_settings(self.alex), old_settings)
        self.assertEqual(self.cm.get_main_menu_greeting(self.alex), self.welcome)
        self.assertEqual(list(self.profile_path(self.alex).parent.glob("*.tmp")), [])

    def test_invalid_greeting_leaves_profile_unchanged(self):
        before = self.profile_path(self.alex).read_bytes()
        self.assertFalse(self.save_greeting(self.alex, "Unsupported greeting"))
        self.assertEqual(self.profile_path(self.alex).read_bytes(), before)


class GreetingInterfaceTests(ProfileFixture):
    def setUp(self):
        super().setUp()
        self.addCleanup(pygame.quit)
        self.addCleanup(game.Fonts.cache.clear)
        with patch("game.ContextManager", return_value=self.cm):
            self.app = game.Game(SimpleNamespace(no_hub=True, keys=False, host="127.0.0.1", port=5000))
        # Feed actual hub messages, keeping all outgoing messages inside the test.
        self.app.send = Mock()

    def enter(self, state, context):
        self.app.handle_message({"type": "state", **state, "context": context})
        self.app.ctx_entered = 0

    def gesture(self, name):
        self.app.handle_message({"type": "gesture", "name": name, "repeat": False})

    def focus_greeting(self):
        for expected in (3, 4, 5):
            self.gesture("fingers_4")
            self.assertEqual(self.app.focus, expected)

    def test_gesture_interface_create_update_delete(self):
        self.enter(self.alex, "SETTINGS")
        self.focus_greeting()
        self.gesture("zone_right")
        self.assertTrue(self.app.dirty)
        self.assertIsNone(self.cm.get_main_menu_greeting(self.alex))
        self.gesture("ok_sign")
        self.assertEqual(self.app.toast["title"], "Greeting created")
        self.assertFalse(self.app.dirty)
        self.gesture("ok_sign")  # a held OK sign must keep the CRUD feedback visible
        self.assertEqual(self.app.toast["title"], "Greeting created")
        self.enter(self.alex, "MAIN_MENU")
        self.assertEqual(self.app.content["subtitle"], "Ready for another run, Alex?")
        self.enter(self.alex, "SETTINGS")
        self.focus_greeting()
        self.gesture("zone_right")
        self.gesture("ok_sign")
        self.assertEqual(self.app.toast["title"], "Greeting updated")
        self.assertEqual(self.cm.get_main_menu_greeting(self.alex), self.challenge)
        self.gesture("zone_right")
        self.gesture("ok_sign")
        self.assertEqual(self.app.toast["title"], "Greeting deleted")
        self.assertNotIn("screen_overrides", self.stored_profile(self.alex))
        self.enter(self.alex, "MAIN_MENU")
        self.assertEqual(self.app.content["subtitle"], self.default)

    def test_guest_cycle_skips_greeting_and_settings_still_work(self):
        self.enter(self.guest, "SETTINGS")
        for expected in (3, 4, 6, 3):     # camera, left-handed, camera view (greeting 5 skipped)
            self.gesture("fingers_4")
            self.assertEqual(self.app.focus, expected)
        self.gesture("fingers_3")
        self.gesture("zone_left")
        self.gesture("ok_sign")
        self.assertEqual(self.app.active_settings["volume"], 0.6)
        self.assertIn("guest", self.app.toast["sub"])
        self.assertIsNone(self.app.greeting_draft)

    def test_existing_controls_and_greeting_use_distinct_drafts(self):
        self.enter(self.alex, "SETTINGS")
        self.gesture("fingers_4")
        self.gesture("zone_right")
        self.assertEqual(self.app.draft["camera_index"], 1)
        self.gesture("fingers_4")
        self.gesture("zone_right")
        self.assertTrue(self.app.draft["left_handed"])
        self.gesture("fingers_4")
        self.gesture("zone_right")
        self.assertEqual(self.app.draft["camera_index"], 1)
        self.gesture("ok_sign")
        self.assertEqual(self.app.active_settings["camera_index"], 1)
        self.assertTrue(self.app.active_settings["left_handed"])
        self.gesture("open_palm")
        self.gesture("ok_sign")
        self.assertEqual(self.cm.get_settings(self.alex), self.cm.default_settings())
        self.assertEqual(self.cm.get_main_menu_greeting(self.alex), self.welcome)

    def test_failed_save_feedback_and_retry(self):
        self.enter(self.alex, "SETTINGS")
        self.focus_greeting()
        self.gesture("zone_right")
        self.app.send.reset_mock()
        with patch.object(self.cm, "_write_json_atomic", return_value=False):
            self.gesture("ok_sign")
        self.assertEqual(self.app.toast["title"], "Save failed")
        self.assertTrue(self.app.dirty)
        self.assertEqual(self.app.greeting_draft, self.welcome)
        self.assertIsNone(self.cm.get_main_menu_greeting(self.alex))
        self.app.send.assert_not_called()
        self.gesture("ok_sign")
        self.assertEqual(self.app.toast["title"], "Greeting created")

    def test_identity_change_discards_previous_players_draft(self):
        self.enter(self.alex, "SETTINGS")
        self.focus_greeting()
        self.gesture("zone_right")
        self.enter(self.sam, "SETTINGS")
        self.assertIsNone(self.app.greeting_draft)
        self.assertFalse(self.app.dirty)
        self.gesture("ok_sign")
        self.assertIsNone(self.cm.get_main_menu_greeting(self.alex))
        self.assertIsNone(self.cm.get_main_menu_greeting(self.sam))

    def test_identity_change_clears_previous_players_save_feedback(self):
        self.enter(self.alex, "SETTINGS")
        self.focus_greeting()
        self.gesture("zone_right")
        self.gesture("ok_sign")
        self.assertEqual(self.app.toast["title"], "Greeting created")
        self.enter(self.guest, "SETTINGS")
        self.assertIsNone(self.app.toast)

    def test_settings_render_for_registered_and_guest_players(self):
        self.enter(self.alex, "SETTINGS")
        self.focus_greeting()
        self.gesture("zone_right")
        self.app.draw_settings(self.app.canvas)
        self.enter(self.guest, "SETTINGS")
        self.app.draw_settings(self.app.canvas)

    def test_existing_contextual_gesture_mappings(self):
        settings = dict(self.alex, context="SETTINGS")
        self.assertEqual(self.cm.resolve_action(settings, "fingers_4"), "focus_4_cycle")
        self.assertEqual(self.cm.resolve_action(settings, "ok_sign"), "save_settings")
        self.assertEqual(self.cm.resolve_action(settings, "open_palm"), "reset_settings")
        self.assertEqual(self.cm.resolve_action(settings, "zone_right"), "setting_increase")
        self.assertEqual(self.cm.resolve_action(self.alex, "ok_sign"), "confirm")
        self.assertEqual(self.cm.resolve_action(dict(self.alex, context="PLAYING"), "thumbs_up"), "pause")
        self.assertEqual(self.cm.resolve_action(dict(self.alex, context="GAME_OVER"), "ok_sign"), "main_menu")
        self.assertIsNone(self.cm.resolve_action(dict(self.alex, context="TRACKING_LOST"), "ok_sign"))

    def test_tracking_loss_freezes_run_and_recovery_resumes(self):
        self.enter(self.alex, "PLAYING")
        run = self.app.run
        run.grace = 0
        self.app.update(0.1)
        distance = run.dist
        self.enter(self.alex, "TRACKING_LOST")
        self.app.update(0.5)
        self.gesture("jump")
        self.assertEqual(run.dist, distance)
        self.assertIsNone(run.jump_t)
        self.enter(self.alex, "PLAYING")
        self.assertIs(self.app.run, run)
        run.grace = 0
        self.app.update(0.1)
        self.assertGreater(run.dist, distance)


if __name__ == "__main__":
    unittest.main()

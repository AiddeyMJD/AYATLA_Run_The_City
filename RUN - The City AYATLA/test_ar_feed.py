"""Tests for the AR companion feed: hub accepts role "ar", forwards run_state, rejects unknown roles."""
import socket
import threading
import time
import unittest

from common import send_msg, recv_msgs
from hub import Hub, lan_addresses


class ArFeedTest(unittest.TestCase):
    def setUp(self):
        self.hub = Hub(port=0)
        threading.Thread(target=self.hub.serve_forever, daemon=True).start()
        self.assertTrue(self.hub.ready.wait(3))

    def tearDown(self):
        self.hub.stop()

    def client(self, role):
        s = socket.create_connection(("127.0.0.1", self.hub.port), timeout=2)
        send_msg(s, {"type": "hello", "role": role})
        return s

    def test_run_state_reaches_ar_and_not_the_sender(self):
        ar, game = self.client("ar"), self.client("game")
        got_ar, got_game = [], []
        for s, box in ((ar, got_ar), (game, got_game)):
            threading.Thread(target=lambda s=s, b=box: [b.append(m) for m in recv_msgs(s)], daemon=True).start()
        time.sleep(0.2)
        send_msg(game, {"type": "run_state", "data": {"score": 5, "lane": 1}})
        time.sleep(0.3)
        self.assertIn("run_state", [m["type"] for m in got_ar])
        self.assertNotIn("run_state", [m["type"] for m in got_game])

    def test_unknown_role_is_rejected(self):
        bad = self.client("intruder")
        time.sleep(0.3)
        bad.settimeout(1)
        try:
            bad.sendall(b"{}\n")
        except OSError:
            return
        try:
            self.assertEqual(bad.recv(10), b"")       # Linux/macOS: closed cleanly
        except (ConnectionAbortedError, ConnectionResetError):
            pass                                      # Windows: the hub's close shows as an abort


@unittest.skipUnless(lan_addresses(), "no network address on this computer")
class RemoteArTest(unittest.TestCase):
    """AR on a second laptop: the hub listens on the network (--lan) but a client that
    is not on this computer may only be the read-only AR viewer."""

    def setUp(self):
        self.hub = Hub(host="0.0.0.0", port=0)
        threading.Thread(target=self.hub.serve_forever, daemon=True).start()
        self.assertTrue(self.hub.ready.wait(3))
        self.lan = lan_addresses()[0]

    def tearDown(self):
        self.hub.stop()

    def remote(self, role):
        s = socket.create_connection((self.lan, self.hub.port), timeout=2)
        send_msg(s, {"type": "hello", "role": role})
        return s

    def local(self, role):
        s = socket.create_connection(("127.0.0.1", self.hub.port), timeout=2)
        send_msg(s, {"type": "hello", "role": role})
        return s

    @staticmethod
    def listen(sock):
        box = []
        threading.Thread(target=lambda: [box.append(m) for m in recv_msgs(sock)], daemon=True).start()
        return box

    def test_remote_ar_sees_only_screen_and_run(self):
        ar = self.remote("ar")
        got = self.listen(ar)
        game, vision = self.local("game"), self.local("vision")
        time.sleep(0.3)
        send_msg(vision, {"type": "face_status", "status": "recognized", "user": "user_01", "name": "Anas"})
        send_msg(vision, {"type": "gaze", "x": 0.5, "y": 0.5})
        send_msg(vision, {"type": "gesture", "gesture": "jump"})
        send_msg(game, {"type": "user", "id": "user_01"})
        send_msg(game, {"type": "run_state", "data": {"score": 5, "lane": 1}})
        send_msg(game, {"type": "context", "value": "PLAYING"})
        time.sleep(0.5)
        kinds = {m["type"] for m in got}
        self.assertEqual(kinds, {"state", "run_state"})
        for m in got:
            if m["type"] == "state":
                self.assertEqual(set(m), {"type", "context"})        # no user, mode or settings
        self.assertIn("PLAYING", [m.get("context") for m in got])

    def test_remote_client_cannot_be_anything_but_ar(self):
        for role in ("game", "vision", "bluetooth"):
            bad = self.remote(role)
            time.sleep(0.3)
            bad.settimeout(1)
            try:
                bad.sendall(b"{}\n")
                self.assertEqual(bad.recv(10), b"")
            except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
                pass

    def test_remote_ar_cannot_change_the_game(self):
        ar = self.remote("ar")
        time.sleep(0.2)
        send_msg(ar, {"type": "context", "value": "PLAYING"})
        send_msg(ar, {"type": "mode", "value": "guest"})
        send_msg(ar, {"type": "user", "id": "intruder"})
        time.sleep(0.4)
        self.assertEqual(self.hub.state["context"], "CALIBRATION")
        self.assertIsNone(self.hub.state["user"])

    def test_this_computer_is_not_treated_as_remote(self):
        vision = self.local("vision")
        time.sleep(0.3)
        send_msg(vision, {"type": "context", "value": "MAIN_MENU"})
        time.sleep(0.3)
        self.assertEqual(self.hub.state["context"], "MAIN_MENU")
        self.assertFalse(self.hub.remote)


if __name__ == "__main__":
    unittest.main()

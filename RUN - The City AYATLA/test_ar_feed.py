"""Tests for the AR companion feed: hub accepts role "ar", forwards run_state, rejects unknown roles."""
import socket
import threading
import time
import unittest

from common import send_msg, recv_msgs
from hub import Hub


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


if __name__ == "__main__":
    unittest.main()

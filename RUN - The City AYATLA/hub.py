"""AYATLA state authority and TCP relay. Run: python hub.py."""
import argparse
import copy
import logging
import math
import socket
import threading
from common import HOST, PORT, CONTEXTS, DEFAULT_SETTINGS, MODES, send_msg, recv_msgs

log = logging.getLogger("ayatla.hub")
ROLES = ("vision", "bluetooth", "game", "ar",   # "ar": Unity AR companion (read-only viewer, Lydia)
         "object_tracker", "action_recognizer",   # Phase IV $1 action recognition (Youssef)
         "experiment")   # experiment.py: hands-vs-object timed trials (listens, sets the context)
# bt_register (game -> bluetooth) and bt_devices (bluetooth -> game) are used
# by the hands-free device registration screen (context BT_REGISTER).
# Phase IV: face_status / face_enroll / expression (face_module.py via vision)
# and adaptation (any module -> game's adaptation arbiter).
FORWARDED = ("gesture", "tracking", "calibration", "mode", "bt_status", "user", "settings",
             "bt_register", "bt_devices",
             "face_status", "face_enroll", "expression",
             "run_state",   # game -> AR companion: live run snapshot (~10 Hz)
             # Phase IV gaze tracking: vision -> game (gaze, gaze_calibration,
             # gaze_status) and game -> vision (gaze_command).
             "gaze", "gaze_calibration", "gaze_status", "gaze_command",
             "objects",     # YOLO tracks (Anas) -> Youssef's $1 / Lydia's AR / game
             # Phase IV $1 actions: object_track (object_tracker -> action_recognizer)
             # and action (action_recognizer / vision -> game, logs).
             "object_track", "action")
# High-rate messages that are forwarded but not written to hub.log (they would
# flood it): the AR run snapshot (10 Hz), gaze (15 Hz), YOLO objects (every
# processed frame) and the repeated face/expression updates.
QUIET_LOG = ("run_state", "gaze", "gaze_status", "gaze_calibration", "objects", "object_track",
             "camera_preview")
# Camera images (vision -> game's in-run camera view) go to the game only.
GAME_ONLY = ("camera_preview",)
QUIET_WHEN_REPEATED = ("face_status", "expression", "face_enroll")   # repeat=True or enrol progress
# AR on a second laptop (hub started with --lan): a connection that does not come from
# this computer may only be the read-only "ar" viewer. It sends nothing but its hello,
# and receives only the screen name and the run snapshot - never faces, gaze, camera
# images, identities or settings.
REMOTE_ROLE = "ar"


def is_loopback(address):
    return address in ("::1", "localhost") or address.startswith("127.")


def lan_addresses():
    """IPv4 addresses other computers can use to reach this one (best effort)."""
    found = []
    try:
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            probe.connect(("8.8.8.8", 80))        # picks the outgoing interface; sends nothing
            found.append(probe.getsockname()[0])
        finally:
            probe.close()
    except OSError:
        pass
    try:
        for ip in socket.gethostbyname_ex(socket.gethostname())[2]:
            if ip not in found:
                found.append(ip)
    except OSError:
        pass
    return [ip for ip in found if not ip.startswith("127.")]


def quiet_log(message):
    kind = message.get("type")
    return kind in QUIET_LOG or (kind in QUIET_WHEN_REPEATED and
                                 (message.get("repeat") or message.get("action") == "progress"))


def valid_setting(key, value):
    """Known settings only; booleans must not pass as numbers."""
    if key == "left_handed":
        return type(value) is bool
    if key == "camera_index":
        return type(value) is int and value >= 0
    if type(value) not in (int, float):
        return False
    try:
        if not math.isfinite(value):
            return False
    except OverflowError:
        return False
    if key in ("gesture_sensitivity", "volume"):
        return 0 <= value <= 1
    return key == "hold_time" and value > 0


class Hub:
    def __init__(self, host=HOST, port=PORT):
        self.host, self.port = host, port
        self.state = {
            "user": None, "mode": None, "context": "CALIBRATION",
            "previous_context": None, "settings": DEFAULT_SETTINGS.copy(),
        }
        # Serialize both changes and notifications to preserve state ordering.
        self.lock = threading.RLock()
        self.clients = {}  # socket -> role (None until hello)
        self.remote = set()  # sockets from other computers (only with --lan)
        self.workers = set()
        self.listener = None
        self.stopping = threading.Event()
        self.ready = threading.Event()

    def _remove(self, sock):
        with self.lock:
            self.clients.pop(sock, None)
            self.remote.discard(sock)
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            sock.close()

    def _remote_view(self, message):
        """What a client on another computer may see (None = nothing)."""
        kind = message.get("type")
        if kind == "state":
            return {"type": "state", "context": message.get("context")}
        if kind == "run_state":
            return message
        return None

    def _send(self, sock, message):
        if sock in self.remote:
            message = self._remote_view(message)
            if message is None:
                return
        try:
            send_msg(sock, message)
        except OSError:
            log.info("[%s] disconnected during send", self.clients.get(sock))
            self._remove(sock)

    def _broadcast(self, message, exclude=None):
        # Called with the lock held. A failed send may remove a client.
        for sock, role in list(self.clients.items()):
            if role is not None and sock is not exclude:
                self._send(sock, message)

    def _state_message(self):
        return {"type": "state", **copy.deepcopy(self.state)}

    def _handle(self, sock, message):
        with self.lock:
            if sock not in self.clients:
                return
            role = self.clients[sock]
            if not quiet_log(message):
                log.info("[%s] %s", role or "unregistered", message)
            kind = message.get("type")
            if sock in self.remote and role is not None:
                return                      # a remote AR viewer only listens
            if role is None:
                new_role = message.get("role")
                if kind != "hello" or new_role not in ROLES:
                    log.warning("[unregistered] First valid message must be hello")
                    self._remove(sock)
                    return
                if sock in self.remote and new_role != REMOTE_ROLE:
                    log.warning("[unregistered] a remote client may only join as %r", REMOTE_ROLE)
                    self._remove(sock)
                    return
                self.clients[sock] = new_role
                threading.current_thread().name = f"client:{new_role}"
                self._send(sock, self._state_message())
                return

            if kind in GAME_ONLY:
                for other, other_role in list(self.clients.items()):
                    if other_role == "game" and other is not sock:
                        self._send(other, message)
                return

            before = copy.deepcopy(self.state)
            if kind == "context":
                value = message.get("value")
                if not isinstance(value, str) or value not in CONTEXTS:
                    log.warning("[%s] Ignoring invalid context", role)
                    return
                self.state["context"] = value
            elif kind == "mode":
                value = message.get("value")
                if value not in MODES:
                    return
                self.state["mode"] = value
                if value == "guest":
                    self.state["user"] = None
            elif kind == "user":
                if "id" not in message:
                    return
                value = message["id"]
                if value is not None and not isinstance(value, str):
                    return
                self.state["user"] = value
            elif kind == "settings":
                updates = {k: v for k, v in message.items() if k != "type"}
                if not updates or not all(valid_setting(k, v) for k, v in updates.items()):
                    log.warning("[%s] Ignoring invalid settings", role)
                    return
                self.state["settings"].update(updates)
            elif kind == "tracking":
                status = message.get("status")
                context = self.state["context"]
                if status == "lost":
                    if context not in ("CALIBRATION", "TRACKING_LOST"):
                        self.state["previous_context"] = context
                        self.state["context"] = "TRACKING_LOST"
                elif status == "found":
                    if context == "TRACKING_LOST":
                        previous = self.state["previous_context"]
                        # A direct request can enter TRACKING_LOST without a
                        # saved context. Keep it until game requests a screen.
                        if previous is not None:
                            self.state["context"] = previous
                else:
                    return
            elif kind == "calibration":
                if self.state["context"] != "CALIBRATION":
                    return
            elif kind == "gaze_calibration":
                # Final results ("done") are always delivered; progress only
                # while the calibration screen is shown.
                if self.state["context"] != "GAZE_CALIBRATION" and not message.get("done"):
                    return
            elif kind not in FORWARDED:
                return

            # Deliberately allow simulated messages from the game test client.
            if kind in FORWARDED:
                self._broadcast(message, exclude=sock)
            if before != self.state:
                self._broadcast(self._state_message())

    def _client_loop(self, sock):
        try:
            for message in recv_msgs(sock):
                if self.stopping.is_set():
                    break
                self._handle(sock, message)
        finally:
            with self.lock:
                role = self.clients.get(sock)
                self._remove(sock)
                self.workers.discard(threading.current_thread())
            log.info("[%s] connection closed", role or "unregistered")

    def serve_forever(self):
        """Retry listener failures every two seconds; one thread per client."""
        while not self.stopping.is_set():
            listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            # Windows SO_REUSEADDR can allow duplicate live listeners.
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            else:
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.settimeout(0.5)
            self.listener = listener
            try:
                listener.bind((self.host, self.port))
                listener.listen()
                self.port = listener.getsockname()[1]  # port=0 for isolated tests
                self.ready.set()
                log.info("[hub] Listening on %s:%s", self.host, self.port)
                while not self.stopping.is_set():
                    try:
                        sock, address = listener.accept()
                    except socket.timeout:
                        continue
                    # Bound blocked sends; recv_msgs tolerates idle timeouts.
                    sock.settimeout(2)
                    worker = threading.Thread(target=self._client_loop, args=(sock,),
                                              name=f"client:unregistered:{address}", daemon=True)
                    with self.lock:
                        if self.stopping.is_set():
                            sock.close()
                            break
                        if not is_loopback(address[0]):
                            self.remote.add(sock)
                            log.info("[hub] remote AR viewer connected from %s", address[0])
                        self.clients[sock] = None
                        self.workers.add(worker)
                        worker.start()
            except OSError as exc:
                if not self.stopping.is_set():
                    log.warning("[hub] %s; retrying in 2 seconds", exc)
            finally:
                self.ready.clear()
                listener.close()
            self.stopping.wait(2)

    def stop(self):
        """Close sockets to unblock receivers, then join client threads."""
        self.stopping.set()
        if self.listener is not None:
            self.listener.close()
        with self.lock:
            for sock in list(self.clients):
                self._remove(sock)
            workers = list(self.workers)
        for worker in workers:
            if worker is not threading.current_thread():
                worker.join(timeout=3)


def main():
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(threadName)s] %(message)s",
                        datefmt="%Y-%m-%d %H:%M:%S")
    ap = argparse.ArgumentParser(description="AYATLA hub")
    ap.add_argument("--camera", type=int, default=None,
                    help="initial settings.camera_index (from the start-up camera picker)")
    ap.add_argument("--lan", action="store_true",
                    help="also accept the read-only AR viewer from another computer on this network")
    args = ap.parse_args()
    hub = Hub(host="0.0.0.0" if args.lan else HOST)
    if args.lan:
        log.info("[hub] AR laptop: set Host to one of %s (port %s) in AyatlaHubClient; allow Python in "
                 "the Windows firewall for PRIVATE networks",
                 ", ".join(lan_addresses()) or "<this computer's IP>", hub.port)
    if args.camera is not None and args.camera >= 0:
        hub.state["settings"]["camera_index"] = args.camera
    try:
        hub.serve_forever()
    except KeyboardInterrupt:
        log.info("[hub] Shutting down")
    finally:
        hub.stop()


if __name__ == "__main__":
    main()

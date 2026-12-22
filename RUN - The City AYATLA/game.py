#!/usr/bin/env python3
"""
AYATLA - "RUN / THE CITY."  Game process (role "game").

    python game.py                 connect to the hub on 127.0.0.1:5000
    python game.py --host H --port P
    python game.py --no-hub        play alone with keyboard fakes (see KEYS)

Design rules (from the shared contract)
  * The hub is the source of truth: the screen shown is ALWAYS state.context.
    To change screens the game only SENDS a context request and waits for the
    new state. (The one exception is --no-hub, where LocalHub plays the hub.)
  * What a gesture MEANS comes from content/screens.json through
    ContextManager.resolve_action(state, gesture) - never hard-coded per key.
  * Colours come from the active profile (guest vs Bluetooth user).

PROTOCOL: every wire detail lives in the PROTOCOL block below and in
Game.handle_message(). One JSON object per line over TCP (shared contract).

  game -> hub   {"type":"hello","role":"game"}
                {"type":"context","value":"MAIN_MENU"}          (request)
                {"type":"mode","value":"bluetooth"|"guest"}
                {"type":"settings","gesture_sensitivity":0.72,"hold_time":2.0,
                 "volume":0.8,"camera_index":0,"left_handed":false}
  hub  -> game  {"type":"state","user":..,"mode":..,"context":..,
                 "previous_context":..,"settings":{...}}
                {"type":"gesture","name":"jump","score":0.91,"repeat":false}
                {"type":"calibration","progress":0..1,"seconds_left":2.4,
                 "camera":true,"body":true,"hands":false,"done":false}
                {"type":"bt_status","status":"scanning|found|not_found"}
                {"type":"user","id":"user_01"|null}
                {"type":"tracking","status":"lost|found"}
                {"type":"face_status","status":"recognized|unknown|searching|no_face|disabled",
                 "user":"user_01","name":"Anas","score":0.61}          (Phase IV)
                {"type":"face_enroll","action":"progress|done|error",...}
                {"type":"expression","state":"neutral|positive|strained",...}
  game -> hub   {"type":"mode","value":"face"} + {"type":"user","id":"user_01"}
                {"type":"face_enroll","action":"start|cancel","user":..,"name":..}
                {"type":"gaze","x":0.51,"y":0.63,"conf":0.74,"valid":true}   (Phase IV)
                {"type":"gaze_calibration",...} / {"type":"gaze_status",...}
  game -> hub   {"type":"gaze_command","action":"restart"}   (GAZE_CALIBRATION)

GAZE (Phase IV, see GAZE_README.md): gaze never triggers an action; it only
changes how the PLAYING screen is presented (adaptation.py) and is recorded
for heatmaps (gaze_heatmap.py).  F2 gaze calibration | F3 live heatmap |
F4 reset heatmap.  --mouse-gaze uses the mouse as a SIMULATED gaze (testing).

DAY / NIGHT: the city sky follows the laptop clock (time_of_day.py): dawn,
morning, afternoon, evening, night.  --time HH:MM fixes the time for demos;
F6 previews each phase, then returns to the clock.

CAMERA: run_ayatla.py asks which camera to use (camera_picker.py) and the
Settings "Camera selection" row switches between the cameras it found
(content/cameras.json). The camera belongs to this machine, not a profile.
While PLAYING, vision sends small camera_preview images (hub -> game only);
the live tracking box shows them with the three lane thirds. Settings row
"Camera view while playing" turns it off (the avatar figure is shown instead).

KEYS (--no-hub):  1-4 fingers_N | O ok_sign | X hold_x (hold the key) |
  Y thumbs_up (pause) | P open_palm | J jump | S squat | Left/Right lean | E object_power_up |
  H two_circles (Main Menu: live gaze heatmap on/off) | V both_two_fingers (Main Menu: gaze cursor) |
  T toggle tracking lost | B mode bluetooth | G mode guest |
  U toggle fake user_01 | C skip calibration | F1 key help | F11 fullscreen
  F fake face recognised (user_01) | M cycle fake expression (neutral/strained/positive)
"""

import argparse
import base64
import binascii
import copy
import csv
import io
import json
import os
import math
import queue
import random
import socket
import sys
import threading
import time
from array import array

import pygame

import time_of_day as tod
from context_manager import ContextManager
from adaptation import AdaptationArbiter, GazeAdaptation, classify_zone, hud_rects
from gaze_heatmap import GazeRecorder

# --------------------------------------------------------------------------
# PROTOCOL (edit here if the shared contract differs)
# --------------------------------------------------------------------------
HUB_HOST, HUB_PORT = "127.0.0.1", 5000

CONTEXTS = ["CALIBRATION", "MAIN_MENU", "GESTURE_GUIDE", "PLAYER_MODE", "PLAYING",
            "PAUSED", "GAME_OVER", "SETTINGS", "QUIT_CONFIRM", "TRACKING_LOST", "BT_REGISTER",
            "FACE_ENROLL", "GAZE_CALIBRATION"]
IDENTIFIED_MODES = ("bluetooth", "face")      # both load the player's saved profile


def msg_bt_register(action, address=None):
    """BT_REGISTER screen -> bluetooth process: start / cancel / confirm."""
    msg = {"type": "bt_register", "action": action}
    if address:
        msg["address"] = address
    return msg


def msg_hello():            return {"type": "hello", "role": "game"}
def msg_context(ctx):       return {"type": "context", "value": ctx}
def msg_mode(mode):         return {"type": "mode", "value": mode}
def msg_user(uid):          return {"type": "user", "id": uid}


def msg_face_enroll(action, user=None, name=None):
    """FACE_ENROLL screen -> vision (face_module): start / cancel."""
    msg = {"type": "face_enroll", "action": action}
    if user:
        msg["user"] = user
    if name:
        msg["name"] = name
    return msg
def msg_gaze_command(a):    return {"type": "gaze_command", "action": a}


def msg_settings(settings):
    """Shared contract: flat fields, and ONLY the five known keys (the hub
    rejects the whole message if any key is unknown). Internally the game
    calls gesture_sensitivity "sensitivity" and also keeps a "camera" name."""
    return {
        "type": "settings",
        "gesture_sensitivity": float(settings.get("gesture_sensitivity",
                                                  settings.get("sensitivity", 0.72))),
        "hold_time": float(settings.get("hold_time", 2.0)),
        "volume": float(settings.get("volume", 0.8)),
        "camera_index": int(settings.get("camera_index", 0)),
        "left_handed": bool(settings.get("left_handed", False)),
    }


# --------------------------------------------------------------------------
# Networking
# --------------------------------------------------------------------------
class NetClient(threading.Thread):
    """Background socket thread. Everything received goes into `inbox`
    (a thread-safe queue) and is drained once per frame by the main loop."""

    def __init__(self, host, port, inbox):
        super().__init__(daemon=True)
        self.host, self.port, self.inbox = host, port, inbox
        self.sock = None
        self.connected = False
        self._lock = threading.Lock()
        self._halt = threading.Event()

    def run(self):
        while not self._halt.is_set():
            try:
                s = socket.create_connection((self.host, self.port), timeout=3)
                s.settimeout(None)
                self.sock = s
                self.connected = True
                self.inbox.put({"type": "_connected"})
                self.send(msg_hello())
                buf = b""
                while not self._halt.is_set():
                    data = s.recv(65536)
                    if not data:
                        break
                    buf += data
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        if line.strip():
                            try:
                                self.inbox.put(json.loads(line.decode("utf-8")))
                            except ValueError:
                                pass
            except OSError:
                pass
            finally:
                was = self.connected
                self.connected = False
                with self._lock:
                    if self.sock:
                        try:
                            self.sock.close()
                        except OSError:
                            pass
                    self.sock = None
                if was:
                    self.inbox.put({"type": "_disconnected"})
            self._halt.wait(2.0)          # retry every 2 seconds (shared contract)

    def send(self, msg):
        with self._lock:
            if self.sock:
                try:
                    self.sock.sendall((json.dumps(msg) + "\n").encode("utf-8"))
                except OSError:
                    pass

    def stop(self):
        self._halt.set()


class LocalHub:
    """--no-hub: a tiny in-process hub that follows the same rules as the real
    one (state, context requests, mode -> bluetooth scan, tracking lost with
    automatic restore, calibration) so the game is fully playable alone."""

    def __init__(self, inbox):
        self.inbox = inbox
        self.connected = True
        self.state = {"context": "CALIBRATION", "mode": "guest", "user": None,
                      "settings": {}, "bt_status": None}
        self.prev_ctx = None
        self.fake_user = None
        self.timers = []
        self.calib_t = 0.0
        self.calib_push = 0.0
        self.fake_expr = "neutral"
        self.gaze_sim = None          # set by Game for --mouse-gaze: () -> (x, y)
        self.gaze_cal = None

    def start(self):
        self.broadcast()

    # -- hub -> game
    def broadcast(self):
        self.inbox.put({"type": "state", "state": copy.deepcopy(self.state)})

    def push(self, msg):
        self.inbox.put(msg)

    # -- game -> hub
    def send(self, msg):
        t = msg.get("type")
        if t == "context":
            if self.state["context"] == "TRACKING_LOST":
                return
            ctx = msg.get("value")
            if ctx in CONTEXTS:
                self.state["context"] = ctx
                if ctx == "CALIBRATION":
                    self.calib_t = 0.0
                if ctx == "GAZE_CALIBRATION" and self.gaze_sim:
                    self._start_gaze_cal()
                self.broadcast()
        elif t == "gaze_command" and msg.get("action") == "restart" and self.gaze_sim:
            self._start_gaze_cal()
        elif t == "mode":
            mode = msg.get("value")
            self.state["mode"] = mode
            self.state["user"] = None
            if mode == "face":
                self.state["bt_status"] = None
            elif mode == "bluetooth":
                self.state["bt_status"] = "scanning"
                self.push({"type": "bt_status", "status": "scanning", "user": None})
                self.timers.append((time.time() + 1.5, self._bt_result))
            else:
                self.state["bt_status"] = None
            self.broadcast()
        elif t == "settings":
            self.state["settings"] = {k: v for k, v in msg.items() if k != "type"}
            self.broadcast()
        elif t == "user":
            self.state["user"] = msg.get("id")
            self.broadcast()
        elif t == "face_enroll" and msg.get("action") == "start":
            # Fake enrolment: progress over ~3 s, then done (nothing is stored).
            uid, name = msg.get("user"), msg.get("name")
            for i in range(1, 6):
                self.timers.append((time.time() + 0.6 * i, lambda i=i: self.push({
                    "type": "face_enroll", "action": "done" if i == 5 else "progress", "user": uid,
                    "name": name, "progress": i / 5, "message": "Slowly turn your head"})))
        elif t == "bt_register":
            # Fake nearby devices; registering logs in as "test_player" (not saved).
            if msg.get("action") == "start":
                self.timers.append((time.time() + 1.0, lambda: self.push({
                    "type": "bt_devices", "status": "scanning", "nearest": "AA:BB:CC:00:00:01",
                    "devices": [{"address": "AA:BB:CC:00:00:01", "name": "Test-Phone", "paired": True,
                                 "rssi": -45, "registered": None},
                                {"address": "AA:BB:CC:00:00:02", "name": None, "rssi": -71, "registered": None},
                                {"address": "AA:BB:CC:00:00:03", "name": "JBL Flip 5", "rssi": -80, "registered": None}]})))
            elif msg.get("action") == "confirm":
                self.push({"type": "bt_devices", "status": "registered", "id": "test_player", "new": True,
                           "name": "Test-Phone", "matched_by": "name", "devices": []})
                self.state.update({"user": "test_player", "mode": "bluetooth", "bt_status": "found"})
                self.push({"type": "bt_status", "status": "found", "user": "test_player", "name": "Test-Phone"})
                self.broadcast()

    def _bt_result(self):
        if self.state["mode"] != "bluetooth":
            return
        if self.fake_user:
            self.state["user"] = self.fake_user
            self.state["bt_status"] = "found"
        else:
            self.state["bt_status"] = "not_found"
        self.push({"type": "bt_status", "status": self.state["bt_status"],
                   "user": self.state["user"]})
        self.broadcast()

    def toggle_tracking(self):
        if self.state["context"] != "TRACKING_LOST":
            self.prev_ctx = self.state["context"]
            self.state["context"] = "TRACKING_LOST"
            self.push({"type": "tracking", "status": "lost"})
        else:
            self.state["context"] = self.prev_ctx or "MAIN_MENU"
            self.push({"type": "tracking", "status": "strong"})
        self.broadcast()

    def skip_calibration(self):
        if self.state["context"] == "CALIBRATION":
            self.push({"type": "calibration", "progress": 1.0, "seconds_left": 0.0,
                       "camera": True, "body": True, "hands": True, "done": True})

    def _start_gaze_cal(self):
        """Run the REAL calibration procedure (gaze.GazeCalibrator) on features
        synthesised from the mouse position - tests the screen and the fit
        without a camera. Clearly a simulation."""
        import random as _r
        from gaze import GazeCalibrator
        self.gaze_cal = GazeCalibrator(validate=True)
        self.gaze_cal.start(time.monotonic())
        self._rng = _r.Random(1)

    def _sim_features(self):
        x, y = self.gaze_sim()
        n = self._rng.gauss
        return {"h": (x - 0.5) * 0.25 + n(0, 0.01), "v": (y - 0.5) * 0.12 + n(0, 0.01),
                "yaw": (x - 0.5) * 0.1 + n(0, 0.005), "pitch": 0.45 + (y - 0.5) * 0.08 + n(0, 0.005),
                "face_x": 0.5, "face_y": 0.3, "face_scale": 0.12, "open": 0.3, "eye_px": 14.0}

    def toggle_fake_user(self):
        self.fake_user = None if self.fake_user else "user_01"
        return self.fake_user

    def fake_face(self):
        self.push({"type": "face_status", "status": "recognized", "user": "user_01",
                   "name": "Anas", "score": 0.61, "repeat": False})

    def cycle_fake_expression(self):
        order = ("neutral", "strained", "positive")
        self.fake_expr = order[(order.index(self.fake_expr) + 1) % len(order)]
        self.push({"type": "expression", "state": self.fake_expr, "confidence": 0.8,
                   "smoothed": {"positive": 0.0, "neutral": 0.0, "strained": 0.0,
                                ("strained" if self.fake_expr == "strained" else self.fake_expr): 0.8},
                   "repeat": False})
        return self.fake_expr

    def tick(self, dt):
        now = time.time()
        for item in list(self.timers):
            if now >= item[0]:
                self.timers.remove(item)
                item[1]()
        if self.gaze_cal is not None and self.state["context"] == "GAZE_CALIBRATION":
            msg = self.gaze_cal.update(self._sim_features(), 1.0, time.monotonic())
            if msg:
                msg["simulated"] = True
                self.push(msg)
                if msg.get("done"):
                    self.gaze_cal = None
        if self.state["context"] == "CALIBRATION":
            self.calib_t += dt
            self.calib_push -= dt
            if self.calib_push <= 0:
                self.calib_push = 0.1
                total = 4.0
                prog = min(1.0, self.calib_t / total)
                self.push({"type": "calibration", "progress": prog,
                           "seconds_left": round(total * (1 - prog), 1),
                           "camera": self.calib_t > 0.2, "body": self.calib_t > 0.8,
                           "hands": self.calib_t > 1.4, "done": prog >= 1.0})


# --------------------------------------------------------------------------
# Colours / drawing helpers
# --------------------------------------------------------------------------
LW, LH = 1920, 1080
FPS = 60
WHITE = (242, 242, 252)


def hexrgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def mix(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


class Theme:
    """Colour scheme derived from the active profile (per-user colour scheme)."""

    def __init__(self, d):
        self.accent = hexrgb(d["accent"])
        self.accent2 = hexrgb(d["accent_2"])
        self.bg = hexrgb(d["background"])
        self.avatar = hexrgb(d["avatar"])
        self.panel = mix(self.bg, (255, 255, 255), 0.055)
        self.panel2 = mix(self.bg, self.accent, 0.16)
        self.border = mix(self.bg, self.accent, 0.30)
        self.text = WHITE
        self.muted = mix(WHITE, self.bg, 0.45)
        self.dim = mix(WHITE, self.bg, 0.72)
        self.gold = (255, 209, 102)
        self.danger = self.accent2


class Fonts:
    NAMES = "inter,segoeui,helveticaneue,helvetica,arial,dejavusans"
    cache = {}

    @classmethod
    def get(cls, size, bold=False, italic=False):
        key = (size, bold, italic)
        if key not in cls.cache:
            cls.cache[key] = pygame.font.SysFont(cls.NAMES, size, bold=bold, italic=italic)
        return cls.cache[key]


def text(surf, s, size, color, pos, anchor="topleft", bold=False, italic=False, alpha=None):
    img = Fonts.get(size, bold, italic).render(str(s), True, color)
    if alpha is not None:
        img.set_alpha(alpha)
    r = img.get_rect(**{anchor: pos})
    surf.blit(img, r)
    return r


def wrap(s, size, maxw, bold=False):
    font = Fonts.get(size, bold)
    lines = []
    for para in str(s).split("\n"):
        cur = ""
        for w in para.split(" "):
            t = (cur + " " + w).strip()
            if font.size(t)[0] <= maxw or not cur:
                cur = t
            else:
                lines.append(cur)
                cur = w
        lines.append(cur)
    return lines


def rrect(surf, rect, color, radius=28, border=None, bw=2):
    """Rounded rect; color may be RGBA (translucent)."""
    rect = pygame.Rect(rect)
    if len(color) == 4 and color[3] < 255:
        tmp = pygame.Surface(rect.size, pygame.SRCALPHA)
        pygame.draw.rect(tmp, color, tmp.get_rect(), border_radius=radius)
        surf.blit(tmp, rect.topleft)
    else:
        pygame.draw.rect(surf, color[:3], rect, border_radius=radius)
    if border:
        pygame.draw.rect(surf, border, rect, width=bw, border_radius=radius)


def pill(surf, center_or_topleft, label, color, bg, size=24, pad=22, h=48,
         anchor="topleft", border=None, icon=None, th=None):
    font = Fonts.get(size, True)
    w = font.size(label)[0] + pad * 2 + (size + 8 if icon else 0)
    r = pygame.Rect(0, 0, w, h)
    setattr(r, anchor, center_or_topleft)
    rrect(surf, r, bg, radius=h // 2, border=border or mix(bg, color, 0.35))
    x = r.x + pad
    if icon:
        draw_icon(surf, icon, x + size // 2, r.centery, size + 4, color)
        x += size + 8
    text(surf, label, size, color, (x, r.centery), "midleft", bold=True)
    return r


def dashed_poly(surf, pts, color, width=3, dash=14, gap=10):
    """Dashed line along a polyline."""
    on, left = True, dash
    for i in range(len(pts) - 1):
        x1, y1 = pts[i]
        x2, y2 = pts[i + 1]
        seg = math.hypot(x2 - x1, y2 - y1)
        if seg == 0:
            continue
        ux, uy = (x2 - x1) / seg, (y2 - y1) / seg
        pos = 0.0
        while pos < seg:
            step = min(left, seg - pos)
            if on:
                pygame.draw.line(surf, color, (x1 + ux * pos, y1 + uy * pos),
                                 (x1 + ux * (pos + step), y1 + uy * (pos + step)), width)
            pos += step
            left -= step
            if left <= 0:
                on = not on
                left = dash if on else gap


def rrect_points(rect, r, steps=8):
    rect = pygame.Rect(rect)
    pts = []
    corners = [(rect.right - r, rect.top + r, -90), (rect.right - r, rect.bottom - r, 0),
               (rect.left + r, rect.bottom - r, 90), (rect.left + r, rect.top + r, 180)]
    for cx, cy, a0 in corners:
        for k in range(steps + 1):
            a = math.radians(a0 + 90 * k / steps)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    pts.append(pts[0])
    return pts


def dot_ring(surf, center, radius, frac, on, off, n=72, dot=6):
    for i in range(n):
        a = -math.pi / 2 + 2 * math.pi * i / n
        p = (center[0] + radius * math.cos(a), center[1] + radius * math.sin(a))
        pygame.draw.circle(surf, on if i / n < frac else off, p, dot)


# ---- icons ---------------------------------------------------------------
def draw_icon(surf, name, cx, cy, s, color, w=None):
    """Small vector icons, s = overall size in px."""
    w = w or max(2, s // 14)
    h = s / 2

    def P(x, y):
        return (cx + x * h, cy + y * h)

    if name == "check":
        pygame.draw.lines(surf, color, False, [P(-.7, 0), P(-.2, .55), P(.75, -.6)], w)
    elif name == "x":
        pygame.draw.line(surf, color, P(-.7, -.7), P(.7, .7), w)
        pygame.draw.line(surf, color, P(.7, -.7), P(-.7, .7), w)
    elif name == "arrow":
        pygame.draw.line(surf, color, P(-.8, 0), P(.8, 0), w)
        pygame.draw.lines(surf, color, False, [P(.2, -.55), P(.8, 0), P(.2, .55)], w)
    elif name == "arrow_left":
        pygame.draw.line(surf, color, P(.8, 0), P(-.8, 0), w)
        pygame.draw.lines(surf, color, False, [P(-.2, -.55), P(-.8, 0), P(-.2, .55)], w)
    elif name == "bluetooth":
        pygame.draw.lines(surf, color, False,
                          [P(-.55, -.45), P(.5, .45), P(0, .9), P(0, -.9), P(.5, -.45), P(-.55, .45)], w)
    elif name in ("person", "jump", "squat", "lean"):
        head = {"jump": P(0, -.55), "squat": P(-.1, -.2), "lean": P(.25, -.7), "person": P(0, -.7)}[name]
        pygame.draw.circle(surf, color, head, max(3, s // 9), w)
        if name == "person":
            pygame.draw.rect(surf, color, (cx - h * .3, cy - h * .45, h * .6, h * .9), w, border_radius=3)
        elif name == "jump":
            pygame.draw.line(surf, color, P(0, -.35), P(0, .25), w)
            pygame.draw.line(surf, color, P(0, -.25), P(-.6, -.75), w)
            pygame.draw.line(surf, color, P(0, -.25), P(.6, -.75), w)
            pygame.draw.line(surf, color, P(0, .25), P(-.45, .85), w)
            pygame.draw.line(surf, color, P(0, .25), P(.45, .85), w)
        elif name == "squat":
            pygame.draw.line(surf, color, P(-.1, 0), P(.1, .45), w)
            pygame.draw.lines(surf, color, False, [P(.1, .45), P(.6, .35), P(.55, .85)], w)
            pygame.draw.line(surf, color, P(-.05, .1), P(.45, .05), w)
        else:
            pygame.draw.line(surf, color, P(.2, -.45), P(-.05, .2), w)
            pygame.draw.line(surf, color, P(-.05, .2), P(-.5, .85), w)
            pygame.draw.line(surf, color, P(-.05, .2), P(.3, .85), w)
            pygame.draw.line(surf, color, P(.1, -.3), P(-.5, -.1), w)
            pygame.draw.line(surf, color, P(.1, -.3), P(.65, -.05), w)
    elif name in ("palm", "fingers"):
        up = 4 if name == "palm" else 2
        gold = (255, 209, 102)
        pygame.draw.rect(surf, gold, (cx - h * .5, cy - h * .05, h, h * .85), w, border_radius=int(h * .3))
        for i in range(up):
            x = cx - h * .38 + i * (h * .76 / max(1, up - 1)) if up > 1 else cx
            pygame.draw.line(surf, gold, (x, cy - h * .05), (x, cy - h * .85), w + 1)
    elif name == "thumb":
        gold = (255, 209, 102)
        # fist (curled fingers) with the thumb pointing up
        pygame.draw.rect(surf, gold, (cx - h * .35, cy - h * .15, h * .9, h * .95), w, border_radius=int(h * .25))
        for i in (1, 2, 3):
            y = cy - h * .15 + i * h * .95 / 4
            pygame.draw.line(surf, gold, (cx + h * .05, y), (cx + h * .55, y), max(1, w - 1))
        pygame.draw.line(surf, gold, P(-.2, -.15), P(-.2, -.95), w + 3)
        pygame.draw.circle(surf, gold, P(-.2, -.95), max(2, (w + 3) // 2))
    elif name == "ok":
        gold = (255, 209, 102)
        pygame.draw.circle(surf, gold, P(-.1, -.1), int(h * .38), w)
        for dx in (.25, .5, .75):
            pygame.draw.line(surf, gold, P(dx, -.1 + dx * .1), P(dx + .05, -.9 + dx * .35), w + 1)
        pygame.draw.rect(surf, gold, (cx - h * .55, cy + h * .25, h * 1.0, h * .6), w, border_radius=int(h * .2))
    elif name == "object":
        L = h * .9
        for sx in (-1, 1):
            for sy in (-1, 1):
                pygame.draw.lines(surf, color, False,
                                  [(cx + sx * L, cy + sy * L * .55), (cx + sx * L, cy + sy * L),
                                   (cx + sx * L * .55, cy + sy * L)], w)
        pygame.draw.polygon(surf, color, [P(0, -.45), P(.4, -.2), P(.4, .3), P(0, .55), P(-.4, .3), P(-.4, -.2)], w)


# ---- characters ------------------------------------------------------------
def blocky_figure(surf, cx, cy, s, lean, body, legs):
    """Front-view figure used in menus (like the Figma mannequin).
    lean in -1..1 shifts head/torso sideways."""
    ox = lean * 26 * s
    pygame.draw.circle(surf, body, (cx + ox * 1.4, cy - 150 * s), 28 * s)
    pygame.draw.rect(surf, body, (cx - 40 * s + ox, cy - 112 * s, 80 * s, 100 * s), border_radius=int(6 * s))
    pygame.draw.rect(surf, body, (cx - 66 * s + ox * 1.1, cy - 112 * s, 20 * s, 96 * s), border_radius=int(5 * s))
    pygame.draw.rect(surf, body, (cx + 46 * s + ox * 1.1, cy - 112 * s, 20 * s, 96 * s), border_radius=int(5 * s))
    pygame.draw.rect(surf, legs, (cx - 36 * s + ox * .3, cy - 6 * s, 30 * s, 100 * s), border_radius=int(5 * s))
    pygame.draw.rect(surf, legs, (cx + 6 * s + ox * .3, cy - 6 * s, 30 * s, 100 * s), border_radius=int(5 * s))


def runner(surf, x, foot_y, s, pose, t, body, legs):
    """Side-view runner (jump / slide / run). foot_y = ground contact."""
    def limb(hip, a1, a2, l1, l2, col, w):
        knee = (hip[0] + math.sin(a1) * l1, hip[1] + math.cos(a1) * l1)
        foot = (knee[0] + math.sin(a2) * l2, knee[1] + math.cos(a2) * l2)
        pygame.draw.line(surf, col, hip, knee, w)
        pygame.draw.line(surf, col, knee, foot, w)
        pygame.draw.circle(surf, col, knee, w // 2)
        return foot

    w = max(4, int(20 * s))
    if pose == "slide":
        hip = (x - 10 * s, foot_y - 36 * s)
        pygame.draw.line(surf, body, hip, (x + 62 * s, foot_y - 70 * s), int(42 * s))
        pygame.draw.circle(surf, body, (x + 92 * s, foot_y - 80 * s), 22 * s)
        pygame.draw.line(surf, body, (x + 40 * s, foot_y - 62 * s), (x + 100 * s, foot_y - 38 * s), w - 4)
        pygame.draw.line(surf, legs, hip, (x - 70 * s, foot_y - 22 * s), w)
        pygame.draw.line(surf, legs, hip, (x - 60 * s, foot_y - 6 * s), w)
        return
    hip = (x, foot_y - 90 * s)
    sh = (x + 12 * s, foot_y - 150 * s)
    if pose == "jump":
        limb(hip, -0.7, 0.2, 48 * s, 46 * s, legs, w)
        limb(hip, 0.8, -0.3, 48 * s, 46 * s, legs, w)
        pygame.draw.line(surf, body, hip, sh, int(40 * s))
        pygame.draw.circle(surf, body, (sh[0] + 8 * s, sh[1] - 34 * s), 22 * s)
        pygame.draw.line(surf, body, sh, (sh[0] - 54 * s, sh[1] - 40 * s), w - 4)
        pygame.draw.line(surf, body, sh, (sh[0] + 62 * s, sh[1] - 38 * s), w - 4)
        return
    ph = t * 11
    a = math.sin(ph) * 0.9
    b = math.sin(ph + math.pi) * 0.9
    limb(hip, a, a - 0.7 - 0.3 * math.cos(ph), 46 * s, 46 * s, legs, w)
    limb(hip, b, b - 0.7 - 0.3 * math.cos(ph + math.pi), 46 * s, 46 * s, legs, w)
    pygame.draw.line(surf, body, hip, sh, int(40 * s))
    pygame.draw.circle(surf, body, (sh[0] + 14 * s, sh[1] - 32 * s), 22 * s)
    pygame.draw.line(surf, body, sh, (sh[0] + math.sin(ph) * 50 * s, sh[1] + 44 * s), w - 4)
    pygame.draw.line(surf, body, sh, (sh[0] + math.sin(ph + math.pi) * 50 * s, sh[1] + 44 * s), w - 4)


# --------------------------------------------------------------------------
# Gameplay logic (no pygame inside: easy to test)
# --------------------------------------------------------------------------
class Run:
    def __init__(self, gp, rng=None):
        self.gp = gp
        self.mod = gp.get("mod", {})
        self.rng = rng or random.Random()
        pl = gp["player"]
        self.jump_dur = pl["jump_duration"]
        self.slide_dur = pl["slide_duration"]
        self.switch_time = pl["lane_switch_time"]
        self.lanes = gp["lane_count"]
        self.lane = self.lanes // 2
        self.lane_x = float(self.lane)
        self.jump_t = None
        self.slide_t = None
        self.t = 0.0
        self.dist = 0.0
        self.speed = gp["base_speed"] * self.mod.get("speed_mult", 1.0)
        self.score_f = 0.0
        self.coins = 0
        self.objs = []
        self.next_row_at = gp["spawn"]["first_row_at"]
        self.stored = self.mod.get("start_powerup")
        self.active = None
        self.active_left = 0.0
        self.over = False
        self.grace = 1.2
        self.events = []
        self.SPAWN_Z = 75.0
        # Expression-based assist (Phase IV): 0 = off, 1 = full assist. It
        # eases the pace; it never changes the score multiplier.
        self.assist_target = 0.0
        self.assist_level = 0.0

    # ---- read-only helpers
    @property
    def score(self):
        return int(self.score_f)

    @property
    def height(self):
        if self.jump_t is None:
            return 0.0
        return math.sin(math.pi * min(1.0, self.jump_t / self.jump_dur))

    @property
    def sliding(self):
        return self.slide_t is not None

    def score_mult(self):
        m = self.mod.get("score_mult", 1.0)
        return m * (2.0 if self.active == "double" else 1.0)

    def powerup_label(self, kind):
        return self.gp["powerups"]["types"][kind]["label"]

    # ---- player input
    def jump(self):
        if self.over or self.grace > 0:
            return
        self.slide_t = None
        if self.jump_t is None:
            self.jump_t = 0.0

    def slide(self):
        if self.over or self.grace > 0:
            return
        self.jump_t = None            # fast-fall
        self.slide_t = 0.0

    def move(self, d):
        if self.over or self.grace > 0:
            return
        self.lane = max(0, min(self.lanes - 1, self.lane + d))

    def set_lane(self, lane):
        """Absolute lane, from where the player stands in the camera picture."""
        if self.over:
            return False
        lane = max(0, min(self.lanes - 1, lane))
        if self.grace > 0:
            self.lane_x = float(lane)     # still "GET READY": just place the runner there
        changed = lane != self.lane
        self.lane = lane
        return changed

    def use_powerup(self):
        if self.stored and not self.over:
            self.active = self.stored
            self.active_left = self.gp["powerups"]["types"][self.stored]["duration"]
            self.stored = None
            self.events.append(("powerup_on", self.active))
            return True
        return False

    # ---- spawning
    def _gap(self):
        sp = self.gp["spawn"]
        g = sp["base_gap"] * self.mod.get("gap_mult", 1.0) - sp["gap_shrink_per_100m"] * (self.dist / 100.0)
        g = max(sp["min_gap"], g)
        return (g + self.rng.uniform(0, 4)) * (1.0 + (ASSIST_GAP_MULT - 1.0) * self.assist_level)

    def _pick(self, table):
        names = list(table)
        weights = [table[n].get("weight", 1) for n in names]
        return self.rng.choices(names, weights)[0]

    def _spawn_row(self, z):
        sp = self.gp["spawn"]
        n = 2 if self.rng.random() < sp["double_row_chance"] else 1
        n = min(n, self.lanes - 1)                       # never wall all lanes
        lanes = self.rng.sample(range(self.lanes), n)
        for ln in lanes:
            kind = self._pick(self.gp["obstacle_types"])
            self.objs.append({"k": "obstacle", "type": kind, "lane": ln, "z": z,
                              "ok": True, "dead": False, "scored": False})
        co = self.gp["coins"]
        if self.rng.random() < co["trail_chance"] * self.mod.get("coin_mult", 1.0):
            ln = self.rng.randrange(self.lanes)
            for i in range(self.rng.randint(co["trail_min"], co["trail_max"])):
                self.objs.append({"k": "coin", "lane": ln, "z": z + 9 + i * co["spacing"], "dead": False})
        pu = self.gp["powerups"]
        if self.rng.random() < pu["spawn_chance"]:
            self.objs.append({"k": "power", "type": self._pick(pu["types"]),
                              "lane": self.rng.randrange(self.lanes), "z": z + 17, "dead": False})

    # ---- simulation
    def update(self, dt):
        if self.over:
            return
        if self.grace > 0:
            self.grace -= dt
            return
        gp = self.gp
        self.t += dt
        # assist eases in/out linearly over ASSIST_EASE_SECONDS (no sudden jumps)
        step = dt / ASSIST_EASE_SECONDS
        if self.assist_level < self.assist_target:
            self.assist_level = min(self.assist_target, self.assist_level + step)
        elif self.assist_level > self.assist_target:
            self.assist_level = max(self.assist_target, self.assist_level - step)
        self.speed = min(gp["max_speed"], gp["base_speed"] + gp["speed_ramp"] * self.t) \
            * self.mod.get("speed_mult", 1.0) * (1.0 - (1.0 - ASSIST_SPEED_MULT) * self.assist_level)
        dz = self.speed * dt
        self.dist += dz
        self.score_f += dz * gp["scoring"]["per_meter"] * self.score_mult()
        for o in self.objs:
            o["z"] -= dz

        # lane glide
        step = dt / max(0.01, self.switch_time)
        if self.lane_x < self.lane:
            self.lane_x = min(self.lane, self.lane_x + step)
        elif self.lane_x > self.lane:
            self.lane_x = max(self.lane, self.lane_x - step)

        if self.jump_t is not None:
            self.jump_t += dt
            if self.jump_t >= self.jump_dur:
                self.jump_t = None
        if self.slide_t is not None:
            self.slide_t += dt
            if self.slide_t >= self.slide_dur:
                self.slide_t = None

        if self.active:
            self.active_left -= dt
            if self.active_left <= 0:
                self.events.append(("powerup_off", self.active))
                self.active = None

        while self.dist + self.SPAWN_Z >= self.next_row_at:
            self._spawn_row(self.next_row_at - self.dist)
            self.next_row_at += self._gap()

        bonus = gp["scoring"]["clear_bonus"]
        for o in self.objs:
            z = o["z"]
            same = abs(self.lane_x - o["lane"]) < 0.55
            if o["k"] == "obstacle":
                if -0.8 < z < 0.9 and same and not o["dead"]:
                    req = gp["obstacle_types"][o["type"]]["requires"]
                    safe = (req == "jump" and self.height > 0.35) or (req == "slide" and self.sliding)
                    if not safe:
                        if self.active == "shield":
                            o["dead"] = True
                            self.events.append(("shield_hit", o["type"]))
                        else:
                            o["ok"] = False
                            self.over = True
                            self.events.append(("crash", o["type"]))
                            return
                if z < -0.8 and not o["scored"]:
                    o["scored"] = True
                    req = gp["obstacle_types"][o["type"]]["requires"]
                    if o["ok"] and not o["dead"] and same and req in ("jump", "slide"):
                        pts = int(bonus * self.score_mult())
                        self.score_f += pts
                        self.events.append(("clear", o["type"], pts))
            elif o["k"] == "coin":
                near = abs(self.lane_x - o["lane"]) < 0.6 or (self.active == "magnet" and z < 16)
                if -0.8 < z < 0.9 and near:
                    o["dead"] = True
                    self.coins += 1
                    self.score_f += gp["coins"]["value"] * self.score_mult()
                    self.events.append(("coin",))
            elif o["k"] == "power":
                if -0.8 < z < 0.9 and same:
                    o["dead"] = True
                    self.stored = o["type"]
                    self.events.append(("powerup_get", o["type"]))
        self.objs = [o for o in self.objs if not o["dead"] and o["z"] > -4]


# --------------------------------------------------------------------------
# Sound (tiny synthesised beeps; silently disabled if no audio device)
# --------------------------------------------------------------------------
class Sfx:
    def __init__(self):
        self.ok = False
        self.sounds = {}
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(44100, -16, 1, 512)
            self.ok = True
        except pygame.error:
            return
        spec = {"select": (660, 70), "confirm": (880, 120), "coin": (1320, 80), "jump": (520, 110),
                "slide": (300, 110), "hit": (130, 380), "clear": (990, 140), "save": (760, 160)}
        for name, (f, ms) in spec.items():
            n = int(44100 * ms / 1000)
            buf = array("h", (int(30000 * math.sin(2 * math.pi * f * i / 44100) * (1 - i / n)) for i in range(n)))
            try:
                self.sounds[name] = pygame.mixer.Sound(buffer=buf.tobytes())
            except pygame.error:
                pass

    def play(self, name, volume):
        s = self.sounds.get(name)
        if s and self.ok:
            s.set_volume(max(0.0, min(1.0, volume)))
            s.play()


# --------------------------------------------------------------------------
# The game
# --------------------------------------------------------------------------
GESTURE_KEYS = {
    pygame.K_1: "fingers_1", pygame.K_2: "fingers_2", pygame.K_3: "fingers_3", pygame.K_4: "fingers_4",
    pygame.K_o: "ok_sign", pygame.K_p: "open_palm", pygame.K_y: "thumbs_up", pygame.K_j: "jump",
    pygame.K_s: "squat", pygame.K_LEFT: "lean_left", pygame.K_RIGHT: "lean_right",
    pygame.K_e: "object_power_up", pygame.K_h: "two_circles", pygame.K_v: "both_two_fingers",
}
INPUT_LOCK = 0.45          # ignore stray gestures right after a screen change
# Vision splits the camera picture into thirds; the player's third is their lane.
ZONES = ("zone_left", "zone_center", "zone_right")


def zone_lane(zone, lanes):
    """zone_left -> first lane, zone_center -> middle lane, zone_right -> last lane."""
    return {"zone_left": 0, "zone_center": lanes // 2, "zone_right": lanes - 1}[zone]


# --------------------------------------------------------------------------
# Phase IV: face login and expression-based adaptation
# --------------------------------------------------------------------------
FACE_WAIT_SECONDS = 4.0     # "Sign in with face": wait this long, then fall back to Bluetooth
ASSIST_SPEED_MULT = 0.85    # assist mode runs at 85 % speed ...
ASSIST_GAP_MULT = 1.2       # ... with 20 % more space between obstacle rows
ASSIST_EASE_SECONDS = 2.0   # the change is eased in/out over this time
ASSIST_MIN_SWITCH = 10.0    # at most one assist on/off change per 10 s
MOTIVATION_SECONDS = 4.5    # how long an expression message stays on screen
# Words shown for the estimated expression. They are about the run, never about
# the player's feelings, and they never change the gameplay.
MOTIVATION = {
    "strained": ["Take a breath. The city will wait for you.",
                 "Easy now. Find your rhythm on the road.",
                 "You are doing fine. Keep your eyes on the lanes."],
    "recovered": ["Welcome back. Back to full speed.",
                  "Nice recovery. The city is yours again."],
    "positive": ["You are in the zone. Keep running the city!",
                 "Great run. Keep it going!",
                 "Smooth moves. Chase your best score!"],
}
# An accepted $1 circle drawn with a tracked object activates the stored power-up.
OBJECT_POWERUP_ACTIONS = frozenset({"obj_circle_cw", "obj_circle_ccw"})
# Gaze cursor (Main Menu only; two fingers on both hands toggles it). Webcam gaze is
# coarse (good calibration = up to 8 % error), so the cursor is smoothed, the
# buttons get a generous margin and the gaze must rest on one briefly.
MENU_CARD = (1000, 300, 800, 122, 140)   # x, first y, width, height, row step of the menu buttons
GAZE_CURSOR_SMOOTH = 0.3     # weight of each new gaze sample (~15 per second)
GAZE_CURSOR_DWELL = 0.35     # s on the same button before it is highlighted
GAZE_CURSOR_MARGIN = 70      # px around the buttons that still counts
GAZE_CURSOR_WAIT = 4.0       # s after calibration to wait for a usable gaze status
ADAPT_LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs", "adaptation.csv")
ADAPT_LOG_FIELDS = ["time", "profile", "context", "source", "slot", "action", "state",
                    "strained", "positive", "confidence"]


# The adaptation arbiter is Abdo's (adaptation.py): one arbiter for gaze AND
# expression. Expression owns the channels game_pace and encouragement.


def log_adaptation(row):
    """Append one adaptation event to logs/adaptation.csv (for the experiments)."""
    try:
        os.makedirs(os.path.dirname(ADAPT_LOG), exist_ok=True)
        new = not os.path.exists(ADAPT_LOG)
        with open(ADAPT_LOG, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=ADAPT_LOG_FIELDS)
            if new:
                w.writeheader()
            w.writerow({k: row.get(k, "") for k in ADAPT_LOG_FIELDS})
    except OSError:
        pass
HORIZON, FOOT_Y, LANE_W, Z0 = 300.0, 960.0, 330.0, 9.0
ROAD_CX = LW / 2


class Game:
    def __init__(self, args):
        pygame.mixer.pre_init(44100, -16, 1, 512)
        pygame.init()
        pygame.display.set_caption("AYATLA · RUN / THE CITY.")
        pygame.display.set_mode((1280, 720), pygame.RESIZABLE)
        self.canvas = pygame.Surface((LW, LH))
        self.clock = pygame.time.Clock()
        self.sfx = Sfx()
        self.cm = ContextManager()
        self.inbox = queue.Queue()
        self.bt_name = None                 # name of the device bluetooth matched
        self.local = None
        if args.no_hub:
            self.local = LocalHub(self.inbox)
            self.net = self.local
        else:
            self.net = NetClient(args.host, args.port, self.inbox)
        self.keys_enabled = args.no_hub or args.keys
        self.adapt_enabled = not getattr(args, "no_adapt", False)
        self.show_help = args.no_hub

        # shared state (mirror of the hub's)
        self.state = {"context": "CALIBRATION", "mode": "guest", "user": None,
                      "settings": {}, "bt_status": None}
        self.context = "CALIBRATION"
        self.connected = args.no_hub
        self.ident = None
        self.profile = self.theme = self.gp = None
        self.active_settings = {}
        self.camera_index = None            # this machine's camera (hub settings), not per profile
        self.cameras = self.load_cameras()
        self.cam_preview = None             # latest camera_preview from vision {"jpg", "at"}
        self.cam_surface = None             # decoded image of cam_preview["jpg"]
        self.cam_surface_src = None
        self.run = None
        self.content = {}
        self.refresh_identity(send=False)

        # ui state
        self.content = self.cm.get_screen_content(self.state)
        self.ctx_entered = time.time()
        self.focus = 0
        self.return_to = None
        self.requested = {}
        self.toast = None
        self.last_gesture = None            # (name, time)
        self.zone = None                    # zone_left / zone_center / zone_right (from vision)
        self.reg = {"devices": [], "nearest": None, "status": None, "message": "",
                    "picked": False, "result": None}   # BT_REGISTER screen
        self.guide_done = set()
        self.guide_back_at = None
        self.calib = {"progress": 0.0, "seconds_left": None, "camera": False,
                      "body": False, "hands": False, "done": False}
        self.tracking_strong = True
        self.bt_status = None
        self.awaiting_bt = False
        # Phase IV: face login, enrolment, expression adaptation
        self.face = {"status": None, "user": None, "name": None, "score": 0.0}
        self.face_wait_until = None          # waiting for a face match after "Sign in"
        self.enroll = {"phase": "consent", "progress": 0.0, "message": "", "user": None,
                       "name": None, "error": None}
        self.expr = {"state": "neutral", "smoothed": {}, "confidence": 0.0, "at": 0.0}
        self.assist_on = False
        self.assist_changed_at = -1e9
        self.motivation = None               # {"text", "until"}: expression message on screen
        self.motivation_state = "neutral"
        self.motivation_index = 0
        self.gaze_cursor = False             # Main Menu gaze cursor (two fingers on both hands)
        self.gaze_cursor_pending = False     # waiting for a calibration to finish first
        self.gaze_cursor_pos = None          # smoothed canvas position
        self.gaze_cursor_hover = (None, 0.0) # (button under the cursor, since)
        self.draft = {}
        self.greeting_draft = None
        self.dirty = False
        self.quit_remaining = 3.0
        self.quit_enter = time.time()
        self.quit_last_hold = None
        self.run = None
        self.last_result = None
        self.x_held = False
        self.x_timer = 0.0
        self.ar_next = 0.0                  # next time a run_state is sent to the AR companion
        self.running = True
        self.t = 0.0
        self.skyline = [(i * 150 - 40, 90 + (i * 53) % 150, 150 + (i * 97) % 260) for i in range(15)]

        # Day/night cycle: follows the laptop clock unless --time or F6 says otherwise.
        self.clock_override = None
        if getattr(args, "time", None):
            try:
                self.clock_override = tod.parse_clock(args.time)
            except ValueError:
                print(f"[game] ignoring --time {args.time!r} (expected HH:MM)")
        self.preview_step = -1               # F6: index into tod.PREVIEW_HOURS, -1 = real clock
        self.sky_cache = {}

        # ---- gaze (Phase IV): tracking state, adaptation, heatmap recording
        # getattr defaults: callers (tests, other launchers) that predate the
        # gaze options still construct a Game with the original behaviour.
        gaze_adaptation = getattr(args, "gaze_adaptation", "on")
        self.gaze_enabled = not getattr(args, "no_gaze", False)
        self.mouse_gaze = getattr(args, "mouse_gaze", False)
        self.gaze = {"valid": False, "conf": 0.0, "t": 0.0}
        self.gaze_source = "mouse" if self.mouse_gaze else "webcam"
        self.gaze_status = {"available": False, "calibrated": False, "quality": "none",
                            "adapt_ok": False, "validation_error": None, "t": 0.0}
        if self.mouse_gaze:
            self.gaze_status.update({"available": True, "calibrated": True, "quality": "simulated",
                                     "adapt_ok": True, "t": float("inf")})
            if self.local:
                self.local.gaze_sim = self.mouse_canvas_pos
        self.gaze_cal = {"phase": None, "target": None, "index": 0, "total": 0, "progress": 0.0,
                         "face": False, "result": None}
        self.gaze_cal_done_at = None
        self.adapt = AdaptationArbiter()
        self.gaze_adapt = GazeAdaptation(self.adapt, enabled=(gaze_adaptation == "on"))
        condition = "adaptive" if gaze_adaptation == "on" else "baseline"
        self.gaze_rec = GazeRecorder(getattr(args, "participant", None) or "anon", condition)
        self.last_mouse_gaze = 0.0
        self.snapshots = {}                 # context -> last frame (heatmap backgrounds)
        self.show_heatmap = False
        self.cue_log_run = []

    # ------------------------------------------------------------ plumbing
    def send(self, msg):
        self.net.send(msg)

    def request(self, ctx):
        """Ask the hub to change screen. Never changes self.context itself."""
        now = time.time()
        if now - self.requested.get(ctx, 0) < 0.35:
            return
        self.requested[ctx] = now
        self.send(msg_context(ctx))

    def vol(self):
        return self.active_settings.get("volume", 0.7)

    def play(self, name):
        self.sfx.play(name, self.vol())

    def set_toast(self, title, sub="", dur=1.6):
        self.toast = {"title": title, "sub": sub, "t0": time.time(), "dur": dur}

    # ------------------------------------------------------ hub -> game
    def drain_inbox(self):
        while True:
            try:
                m = self.inbox.get_nowait()
            except queue.Empty:
                return
            self.handle_message(m)

    def handle_message(self, m):
        t = m.get("type")
        if t == "state":
            self.apply_state(m.get("state", m))
        elif t == "gesture":
            g = m.get("gesture") or m.get("name")
            if g:
                self.on_gesture(g, bool(m.get("repeat")))
        elif t == "calibration":
            p = m.get("progress", 0.0)
            if p > 1.0:
                p /= 100.0
            self.calib.update({"progress": p, "seconds_left": m.get("seconds_left"),
                               "camera": bool(m.get("camera")), "body": bool(m.get("body")),
                               "hands": bool(m.get("hands")), "done": bool(m.get("done"))})
            if self.calib["done"] and self.context == "CALIBRATION":
                # Body calibration done -> gaze calibration (if vision offers
                # gaze), otherwise straight to the menu as before.
                self.request("GAZE_CALIBRATION" if self.gaze_ready() else "MAIN_MENU")
        elif t == "bt_status":
            if m.get("name"):
                self.bt_name = m["name"]             # names a brand-new profile
            self.on_bt_status(m.get("status"), m.get("user"))
        elif t == "bt_devices":
            self.on_bt_devices(m)
        elif t == "face_status":
            self.on_face_status(m)
        elif t == "face_enroll":
            self.on_face_enroll(m)
        elif t == "expression":
            self.on_expression(m)
        elif t == "action":
            self.on_action(m)
        elif t == "camera_preview":
            if isinstance(m.get("jpg"), str):
                self.cam_preview = {"jpg": m["jpg"], "at": time.time()}
        elif t == "tracking":
            st = m.get("status")
            self.tracking_strong = not (m.get("lost") or st in ("lost", "TRACKING_LOST"))
        elif t == "gaze":
            if not self.mouse_gaze:
                self.on_gaze(m)
        elif t == "gaze_status":
            if not self.mouse_gaze:
                self.gaze_status.update({k: m.get(k) for k in
                                         ("available", "calibrated", "quality", "adapt_ok",
                                          "validation_error")})
                self.gaze_status["t"] = time.time()
                self.gaze_rec.set_calibration(self.gaze_status["quality"],
                                              self.gaze_status["validation_error"])
        elif t == "gaze_calibration":
            self.on_gaze_calibration(m)
        elif t == "_connected":
            self.connected = True
        elif t == "_disconnected":
            self.connected = False

    def apply_state(self, new):
        new = {k: v for k, v in new.items() if k != "type"}
        old_ctx = self.context
        self.state.update(new)
        settings = new.get("settings")
        cam = settings.get("camera_index") if isinstance(settings, dict) else None
        if isinstance(cam, int) and not isinstance(cam, bool) and cam != self.camera_index:
            self.camera_index = cam
            self.use_machine_camera(self.active_settings)
            if self.context == "SETTINGS" and not self.dirty:
                self.use_machine_camera(self.draft)
        if "bt_status" in new and new["bt_status"] != self.bt_status:
            self.on_bt_status(new["bt_status"], None)
        if self.state.get("mode") != "bluetooth":
            self.bt_status = None
        self.refresh_identity()
        ctx = self.state.get("context")
        if ctx and ctx != old_ctx:
            self.context = ctx
            self.on_enter(ctx, old_ctx)
        self.content = self.cm.get_screen_content(self.state)

    def refresh_identity(self, send=True):
        uid = self.state.get("user")
        mode = self.state.get("mode")
        if mode in IDENTIFIED_MODES and uid and not self.cm.has_profile(uid):
            # First time this player plays: name the profile after the device
            # (Bluetooth) or the name stored with the face template (face).
            name = self.face.get("name") if mode == "face" else self.bt_name
            self.cm.create_profile(uid, name or uid, persist=self.local is None)
        ident = self.cm.profile_id(self.state)
        if ident == self.ident:
            return
        first = self.ident is None
        self.ident = ident
        self.profile = self.cm.get_profile(self.state)
        # Saved progress: completed gesture-guide cards come back with the player.
        self.guide_done = set(self.cm.get_progress(self.state)["guide_done"])
        self.theme = Theme(self.cm.get_theme(self.state))
        self.gp = self.cm.get_gameplay(self.state)
        self.active_settings = self.cm.get_settings(self.state)
        self.use_machine_camera(self.active_settings)       # a login must not switch the camera
        self.active_settings.setdefault("camera_view", True)  # profiles saved before this option
        self.content = self.cm.get_screen_content(self.state)
        if self.context == "SETTINGS":
            self.begin_settings()              # never save a previous player's draft
            self.focus = 0
            self.toast = None
        if send and not first:
            self.send(msg_settings(self.active_settings))      # vision uses these
        if self.run is not None and self.run.t < 0.01 and not self.run.over:
            self.run = Run(self.gp)                            # identity arrived late

    def on_bt_status(self, status, user):
        self.bt_status = status
        if user and not self.state.get("user"):
            self.state["user"] = user
            self.state["mode"] = "bluetooth"
            self.refresh_identity()
        if status == "found" and self.context in ("PLAYER_MODE", "BT_REGISTER") and self.awaiting_bt:
            self.awaiting_bt = False
            self.run = None
            self.request("PLAYING")
        elif status == "not_found" and self.context != "BT_REGISTER":
            self.awaiting_bt = False

    # ---------------------------------------------- Phase IV: face identity
    def on_face_status(self, m):
        self.face = {"status": m.get("status"), "user": m.get("user"), "name": m.get("name"),
                     "score": float(m.get("score") or 0.0), "message": m.get("message", "")}
        if self.context != "PLAYER_MODE" or self.face_wait_until is None:
            return
        if self.face["status"] == "recognized" and self.face["user"]:
            self.face_login()
        elif self.face["status"] == "disabled":
            self.face_fallback("Face sign-in is not available")

    def face_login(self):
        """Log in the recognised face: same profile as Bluetooth would load."""
        uid, name = self.face["user"], self.face.get("name")
        self.face_wait_until = None
        self.awaiting_bt = False
        self.send(msg_mode("face"))
        self.send(msg_user(uid))
        self.state.update({"mode": "face", "user": uid})        # until the hub's state arrives
        self.refresh_identity()
        self.play("confirm")
        self.set_toast(f"Welcome back, {self.profile.get('display_name') or name or uid}!",
                       f"Recognised by face · match {self.face['score']:.2f}", 2.2)
        self.run = None
        self.request("PLAYING")

    def face_fallback(self, why):
        """Face not recognised in time: fall back to Bluetooth (then Guest)."""
        self.face_wait_until = None
        self.set_toast(why, "Trying Bluetooth instead…", 2.2)
        self.do_action("start_bluetooth")

    def new_user_id(self):
        used = set(self.cm.profiles)
        try:
            with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "users.json"),
                      encoding="utf-8") as f:
                used |= {u.get("id") for u in json.load(f).get("users", [])}
        except (OSError, ValueError):
            pass
        n = 1
        while f"user_{n:02d}" in used:
            n += 1
        return f"user_{n:02d}"

    def on_face_enroll(self, m):
        if self.context != "FACE_ENROLL" or m.get("user") != self.enroll["user"]:
            return
        action = m.get("action")
        if action == "progress":
            self.enroll.update(progress=float(m.get("progress", 0.0)), message=m.get("message", ""))
        elif action == "error":
            self.enroll.update(phase="error", error=m.get("message", "Enrolment failed"))
        elif action == "done":
            uid, name = self.enroll["user"], self.enroll["name"]
            self.enroll.update(phase="done", progress=1.0)
            self.cm.create_profile(uid, name, overwrite=False, persist=self.local is None)
            self.face = {"status": "recognized", "user": uid, "name": name, "score": 1.0}
            self.play("save")
            self.set_toast("Face registered", f"Welcome, {name}! Starting your run…", 2.4)
            self.send(msg_mode("face"))
            self.send(msg_user(uid))
            self.state.update({"mode": "face", "user": uid})
            self.refresh_identity()
            self.run = None
            self.request("PLAYING")

    def start_enrollment(self):
        """Consent given (OK sign): start collecting face templates."""
        if self.enroll["phase"] != "consent":
            return
        uid = self.state.get("user") if self.state.get("mode") in IDENTIFIED_MODES else None
        if uid:
            name = self.profile.get("display_name") or uid      # attach face to the signed-in player
        else:
            uid = self.new_user_id()
            name = f"Player {uid.split('_')[-1].lstrip('0') or '0'}"
        self.enroll.update(phase="capturing", user=uid, name=name, progress=0.0,
                           message="Look at the camera", error=None)
        self.play("confirm")
        self.send(msg_face_enroll("start", uid, name))

    # ----------------------------------- Phase IV: expression adaptation
    def on_expression(self, m):
        self.expr = {"state": m.get("state", "neutral"), "smoothed": m.get("smoothed") or {},
                     "confidence": float(m.get("confidence") or 0.0), "at": time.time()}

    # ----------------------------------- Phase IV: $1 object actions
    def on_action(self, m):
        """`action` messages from the $1 recognizer. An accepted OBJECT circle
        (either direction) activates the stored power-up, so the player can use
        a real object the same way as the "show your object" hand pose. Skeleton
        actions are telemetry only: the existing gesture controls keep the game,
        so one movement never triggers two commands."""
        if m.get("source") != "object" or not m.get("accepted", True):
            return
        if m.get("name") in OBJECT_POWERUP_ACTIONS and self.context == "PLAYING":
            self.on_gesture("object_power_up", False)

    # ----------------------------------- Phase IV: expression messages
    def update_motivation(self, now, state):
        """Short project-related message when the estimated expression changes
        (strained -> support, positive -> praise, strained -> calmer -> welcome back).
        Words only: they never change the gameplay."""
        prev, self.motivation_state = self.motivation_state, state
        if state == prev:
            return
        if state == "strained":
            kind = "strained"
        elif prev == "strained":
            kind = "recovered"              # was strained, now neutral or positive
        elif state == "positive":
            kind = "positive"
        else:
            return                          # positive -> neutral: nothing to say
        pool = MOTIVATION[kind]
        if not pool:
            return
        text_ = pool[self.motivation_index % len(pool)]
        self.motivation_index += 1
        self.motivation = {"text": text_, "until": now + MOTIVATION_SECONDS}
        self.log_adapt("message", state)

    def expression_allowed(self):
        return self.adapt_enabled and bool(self.profile.get("expression_adaptation", True))

    def update_adaptation(self, now):
        """Expression -> Abdo's arbiter (source "emotion"): channel game_pace
        ("assist"/"normal") and encouragement ("in_the_zone"). Dwell/hysteresis
        already happened in vision; here: at most one assist change per
        ASSIST_MIN_SWITCH s, only while playing. While gaze's eyes-on-road
        safety cue is shown the arbiter DEFERS the pace change until it ends."""
        r = self.run
        if self.context != "PLAYING" or r is None or r.over or not self.expression_allowed():
            return
        stale = now - self.expr["at"] > 5.0               # no estimate lately -> neutral
        state = "neutral" if stale else self.expr["state"]
        want = state == "strained"
        self.update_motivation(now, state)
        if want != self.assist_on and now - self.assist_changed_at >= ASSIST_MIN_SWITCH:
            self.assist_on, self.assist_changed_at = want, now
            applied = self.adapt.request("emotion", "game_pace", "assist" if want else "normal")
            if want and applied:
                self.set_toast("Assist mode", "Easing the pace for a moment", 2.0)
            self.log_adapt(("assist_on" if want else "assist_off") + ("" if applied else "_deferred"), state)
        # "In the zone" is a label only: smiling never changes the gameplay.
        zone = state == "positive" and not self.assist_on
        if zone and self.adapt.get("encouragement") != "in_the_zone":
            if self.adapt.request("emotion", "encouragement", "in_the_zone"):
                self.log_adapt("in_the_zone", state)
        elif not zone and self.adapt.get("encouragement") == "in_the_zone":
            self.adapt.clear("emotion", "encouragement")
        r.assist_target = 1.0 if self.adapt.get("game_pace") == "assist" else 0.0

    def log_adapt(self, action, state):
        sm = self.expr.get("smoothed") or {}
        log_adaptation({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "profile": self.ident,
                        "context": self.context, "source": "expression", "slot": "pace",
                        "action": action, "state": state, "strained": sm.get("strained", ""),
                        "positive": sm.get("positive", ""), "confidence": self.expr.get("confidence", "")})

    def on_bt_devices(self, m):
        """Messages from the bluetooth process while registering a device."""
        if self.context != "BT_REGISTER":
            return
        status = m.get("status")
        self.reg["status"] = status
        if status == "scanning":
            self.reg["devices"] = m.get("devices") or []
            self.reg["nearest"] = m.get("nearest")
            if not self.reg["picked"]:
                self.focus = 0                       # the strongest signal is listed first
            self.focus = min(self.focus, max(0, len(self.reg["devices"]) - 1))
        elif status == "registered":
            uid, name = m.get("id"), m.get("name")
            # A NEW registration always gets a fresh profile named after the
            # device (never an old one that happens to use the same id).
            self.cm.create_profile(uid, name, overwrite=bool(m.get("new")), persist=self.local is None)
            self.reg["result"] = {"id": uid, "name": name, "matched_by": m.get("matched_by")}
            self.play("save")
            self.set_toast("Device registered", f"Welcome, {name}!", 2.4)
        else:                                        # error / timeout
            self.reg["message"] = m.get("message", "")

    # ----------------------------------------------------- screen entry
    def on_enter(self, ctx, old):
        now = time.time()
        if old and old not in ("TRACKING_LOST", "GAZE_CALIBRATION", "CALIBRATION"):
            self.snapshots[old] = self.canvas.copy()          # heatmap background
        if ctx == "GAZE_CALIBRATION":
            self.gaze_cal.update({"phase": "starting", "target": None, "result": None,
                                  "index": 0, "progress": 0.0})
            self.gaze_cal_done_at = None
        self.content = self.cm.get_screen_content(self.state)   # content of the NEW screen
        self.ctx_entered = now
        self.focus = 0
        self.toast = None
        self.motivation, self.motivation_state = None, "neutral"
        if ctx in ("MAIN_MENU", "PLAYER_MODE", "GAME_OVER", "GESTURE_GUIDE"):
            self.run = None
        if old == "BT_REGISTER" and ctx != "TRACKING_LOST" and not self.reg["result"]:
            self.send(msg_bt_register("cancel"))     # left without registering
        if old == "FACE_ENROLL" and ctx != "TRACKING_LOST" and self.enroll["phase"] == "capturing":
            self.send(msg_face_enroll("cancel"))     # left before the face was registered
        if old == "PLAYER_MODE":
            self.face_wait_until = None
        if ctx == "BT_REGISTER":
            self.reg = {"devices": [], "nearest": None, "status": None, "message": "",
                        "picked": False, "result": None}
            self.awaiting_bt = True                  # log in + start once registered
            self.send(msg_mode("bluetooth"))
            self.send(msg_bt_register("start"))
        elif ctx == "FACE_ENROLL":
            if old != "TRACKING_LOST" or self.enroll["phase"] in ("done", "error"):
                self.enroll = {"phase": "consent", "progress": 0.0, "message": "", "user": None,
                               "name": None, "error": None}
        elif ctx == "PLAYER_MODE":
            self.bt_status = None
            self.awaiting_bt = False
            self.face_wait_until = None
        elif ctx == "PLAYING":
            if self.run is None:
                self.run = Run(self.gp)
                if self.assist_on:                   # still assisted from the last run
                    self.run.assist_target = self.run.assist_level = 1.0
                self.gaze_rec.new_run()               # new heatmap session
                self.gaze_adapt.reset()
                if self.zone:                        # start in the lane the player stands in
                    self.run.set_lane(zone_lane(self.zone, self.run.lanes))
            else:
                self.run.grace = 1.2                 # resume: short "GET READY"
        elif ctx == "SETTINGS":
            self.begin_settings()
        elif ctx == "QUIT_CONFIRM":
            self.quit_remaining = self.content["params"]["seconds"]
            self.quit_enter = now
            self.quit_last_hold = None
        elif ctx == "GESTURE_GUIDE":
            self.guide_back_at = None
        elif ctx == "CALIBRATION":
            self.calib["done"] = False
        self.content = self.cm.get_screen_content(self.state)

    # --------------------------------------------------------- gestures
    def on_gesture(self, name, repeat):
        now = time.time()
        if name in ZONES:
            self.zone = name                          # remembered on every screen
        if self.context == "TRACKING_LOST":
            return
        if not repeat:
            self.last_gesture = (name, now)
        if self.context == "QUIT_CONFIRM":
            if name == "hold_x":
                self.quit_last_hold = now            # repeat:true keeps it alive
            return
        if repeat:
            # Zone repeats keep the lane in sync with where the player stands;
            # other repeats only matter for quit.
            if name in ZONES and self.context == "PLAYING" and self.run is not None:
                self.run.set_lane(zone_lane(name, self.run.lanes))
            return
        if now - self.ctx_entered < INPUT_LOCK and self.context != "PLAYING":
            return
        action = self.cm.resolve_action(self.state, name)
        if action:
            self.do_action(action, name)

    def gesture_text(self, name):
        gl = self.content.get("gesture_labels", {}).get(name, {})
        return gl.get("detected", name)

    def do_action(self, action, gesture=None):
        c = self.content
        opts = c.get("options", [])
        ctx = self.context

        if ctx == "BT_REGISTER" and action.startswith("focus_") and action[6:].isdigit():
            idx = int(action[6:]) - 1
            if idx < len(self.reg["devices"]):
                self.focus, self.reg["picked"] = idx, True
                self.play("select")
        elif action == "register_device":
            devices = self.reg["devices"]
            if self.reg["result"] is None and 0 <= self.focus < len(devices):
                self.reg["status"] = "registering"
                self.play("confirm")
                self.send(msg_bt_register("confirm", devices[self.focus]["address"]))
        elif action.startswith("focus_") and action[6:].isdigit():
            self.focus_option(int(action[6:]) - 1)
        elif action == "focus_4_cycle":
            # Four fingers cycle the remaining settings, including the greeting
            # for registered players. Guests skip the greeting row.
            choices = [i for i, o in enumerate(opts) if o.get("finger") == 4
                       and (o["kind"] != "greeting" or self.ident != "guest")]
            if choices:
                index = choices.index(self.focus) + 1 if self.focus in choices else 0
                self.focus = choices[index % len(choices)]
                self.play("select")
        elif action == "focus_bluetooth":
            self.focus = 0
            self.play("select")
        elif action == "focus_guest":
            self.focus = 1
            self.bt_status = None
            self.face_wait_until = None
            self.play("select")
        elif action == "confirm":
            if 0 <= self.focus < len(opts):
                self.play("confirm")
                self.do_action(opts[self.focus]["action"])
        elif action.startswith("goto:"):
            target = action[5:]
            if target in ("SETTINGS", "QUIT_CONFIRM"):
                self.return_to = ctx
            self.request(target)
        elif action == "back":
            self.go_back()
        elif action == "resume":
            self.request("PLAYING")
        elif action == "restart":
            self.run = None
            self.request("PLAYING")
        elif action == "main_menu":
            self.request("MAIN_MENU")
        elif action == "start_face":
            st = self.face.get("status")
            if st == "recognized" and self.face.get("user"):
                self.face_login()
            elif st == "disabled":
                self.face_fallback("Face sign-in is not available")
            else:
                self.face_wait_until = time.time() + FACE_WAIT_SECONDS
                self.bt_status = None
                self.play("confirm")
        elif action == "face_enroll_consent":
            self.start_enrollment()
        elif action == "start_bluetooth":
            self.bt_status = "scanning"
            self.awaiting_bt = True
            self.send(msg_mode("bluetooth"))
        elif action == "start_guest":
            self.awaiting_bt = False
            self.send(msg_mode("guest"))
            self.run = None
            self.request("PLAYING")
        elif action in ("jump", "slide", "lane_left", "lane_right", "lane_zone", "use_powerup", "pause"):
            self.gameplay_action(action, gesture)
        elif action == "setting_decrease":
            self.adjust_setting(-1)
        elif action == "setting_increase":
            self.adjust_setting(+1)
        elif action == "save_settings":
            self.save_settings()
        elif action == "reset_settings":
            self.draft = self.cm.default_settings()
            self.dirty = True
            self.set_toast("Defaults restored", c["notes"]["reset"], 2.4)
        elif action.startswith("practice:"):
            self.practice(action[9:], gesture)
        elif action == "gaze_recalibrate":
            if self.gaze_cal["phase"] in ("done", "failed"):
                self.play("confirm")
                self.gaze_cal.update({"phase": "starting", "result": None, "target": None})
                self.gaze_cal_done_at = None
                self.send(msg_gaze_command("restart"))
        elif action == "gaze_continue":
            self.play("confirm")
            self.request("MAIN_MENU")
        elif action == "toggle_heatmap":
            self.toggle_heatmap()
        elif action == "toggle_gaze_cursor":
            self.toggle_gaze_cursor()

    # ---- gaze cursor (Main Menu)
    def gaze_cursor_allowed(self):
        """Calibrated and accurate enough (good or fair) for pointing at buttons."""
        st = self.gaze_status
        return self.gaze_ready() and bool(st.get("calibrated")) and bool(st.get("adapt_ok"))

    def toggle_gaze_cursor(self):
        if self.gaze_cursor:
            self.gaze_cursor = False
            self.gaze_cursor_pos = None
            self.play("confirm")
            self.set_toast("Gaze cursor", "OFF", 1.5)
            return
        if not self.gaze_ready():
            self.set_toast("Gaze cursor", "Gaze tracking is not available", 2.0)
            return
        if not self.gaze_cursor_allowed():
            self.gaze_cursor_pending = True               # turns on after a good calibration
            self.play("confirm")
            self.request("GAZE_CALIBRATION")
            return
        self.enable_gaze_cursor()

    def enable_gaze_cursor(self):
        self.gaze_cursor, self.gaze_cursor_pending = True, False
        self.gaze_cursor_pos, self.gaze_cursor_hover = None, (None, 0.0)
        self.play("confirm")
        self.set_toast("Gaze cursor ON", "Look at a button, then show OK", 2.5)

    def menu_card_at(self, px, py):
        """Index of the Main Menu button at canvas point (px, py), with a margin; None if none."""
        x0, y0, w, h, step = MENU_CARD
        n = len(self.content.get("options", []))
        m = GAZE_CURSOR_MARGIN
        if n == 0 or not (x0 - m <= px <= x0 + w + m):
            return None
        if py < y0 - m or py > y0 + (n - 1) * step + h + m:
            return None
        i = int((py - (y0 - (step - h) / 2)) // step)
        return max(0, min(n - 1, i))

    def update_gaze_cursor(self, now):
        if self.gaze_cursor_pending and self.context == "MAIN_MENU" and now - self.ctx_entered > 0.5:
            if self.gaze_cursor_allowed():
                self.enable_gaze_cursor()
            elif now - self.ctx_entered > GAZE_CURSOR_WAIT:
                self.gaze_cursor_pending = False
                self.set_toast("Gaze cursor", "Calibration not accurate enough - try again", 2.5)
        if not (self.gaze_cursor and self.context == "MAIN_MENU"):
            return
        g = self.gaze
        if not g.get("valid"):
            self.gaze_cursor_hover = (None, now)
            return
        x, y = g["x"] * LW, g["y"] * LH
        if self.gaze_cursor_pos is None:
            self.gaze_cursor_pos = (x, y)
        else:
            px, py = self.gaze_cursor_pos
            a = GAZE_CURSOR_SMOOTH
            self.gaze_cursor_pos = (px + (x - px) * a, py + (y - py) * a)
        idx = self.menu_card_at(*self.gaze_cursor_pos)
        hover, since = self.gaze_cursor_hover
        if idx != hover:
            self.gaze_cursor_hover = (idx, now)
        elif idx is not None and idx != self.focus and now - since >= GAZE_CURSOR_DWELL:
            self.focus = idx                               # OK now confirms this button
            self.play("select")

    def draw_gaze_cursor(self, s):
        th = self.theme
        pill(s, (1000, 236), "GAZE CURSOR · look at a button, show OK · two fingers on both hands = off",
             mix(th.accent, WHITE, .3), th.panel2, size=20, h=42)
        if self.gaze_cursor_pos is None:
            return
        x, y = int(self.gaze_cursor_pos[0]), int(self.gaze_cursor_pos[1])
        pygame.draw.circle(s, (0, 0, 0), (x, y), 26, 6)
        pygame.draw.circle(s, th.accent, (x, y), 24, 4)
        pygame.draw.circle(s, WHITE, (x, y), 5)

    def toggle_heatmap(self):
        """Live gaze heatmap overlay on/off (two closed circles on the Main Menu, or F3)."""
        self.show_heatmap = not self.show_heatmap
        self.play("confirm")
        if self.show_heatmap and not self.gaze_enabled:
            self.set_toast("Live gaze heatmap", "Gaze tracking is off - nothing to show", 2.0)
        else:
            self.set_toast("Live gaze heatmap", "ON" if self.show_heatmap else "OFF", 1.5)

    def focus_option(self, idx):
        if 0 <= idx < len(self.content.get("options", [])):
            self.focus = idx
            self.play("select")

    def go_back(self):
        target = self.content.get("back_to")
        if not target:
            return
        if target == "@return":
            self.request(self.return_to or "MAIN_MENU")
        elif target.startswith("action:"):
            self.do_action(target[7:])
        else:
            self.request(target)

    # ---- gameplay actions
    def gameplay_action(self, action, gesture):
        if action == "pause":
            self.request("PAUSED")
            return
        r = self.run
        if self.context != "PLAYING" or r is None or r.over:
            return
        if action == "jump":
            r.jump(); self.play("jump"); self.set_toast(self.gesture_text(gesture), "Jump!", 1.0)
        elif action == "slide":
            r.slide(); self.play("slide"); self.set_toast(self.gesture_text(gesture), "Slide!", 1.0)
        elif action == "lane_left":
            r.move(-1); self.set_toast(self.gesture_text(gesture), "Lane changed", 1.0)
        elif action == "lane_right":
            r.move(+1); self.set_toast(self.gesture_text(gesture), "Lane changed", 1.0)
        elif action == "lane_zone" and gesture in ZONES:
            if r.set_lane(zone_lane(gesture, r.lanes)):
                self.set_toast(self.gesture_text(gesture), "Lane changed", 1.0)
        elif action == "use_powerup":
            if not r.use_powerup():
                self.set_toast(self.gesture_text(gesture), "No power-up to activate", 1.2)

    def consume_run_events(self):
        r = self.run
        for ev in r.events:
            kind = ev[0]
            if kind == "coin":
                self.play("coin")
            elif kind == "clear":
                spec = self.gp["obstacle_types"][ev[1]]
                self.play("clear")
                self.set_toast(spec["label"], spec["sub"].format(bonus=ev[2]), 1.5)
            elif kind == "powerup_get":
                self.play("confirm")
                self.set_toast("Power-up collected", f"{r.powerup_label(ev[1])} ready · show your object", 2.0)
            elif kind == "powerup_on":
                self.play("save")
                self.set_toast("Power-up active", r.powerup_label(ev[1]), 1.5)
            elif kind == "powerup_off":
                self.set_toast("Power-up ended", "", 1.2)
            elif kind == "shield_hit":
                self.play("hit")
                self.set_toast("Shield absorbed the hit", "", 1.2)
            elif kind == "crash":
                self.play("hit")
        r.events = []

    def emit_run_state(self, force=False):
        """Optional feed for the Unity AR companion (role "ar"). ~10 Hz while playing.
        Read-only: it never changes the game. Everything sits under "data" so
        other hub clients cannot confuse it with their own fields."""
        now = time.time()
        r = self.run
        if r is None or (not force and now < self.ar_next):
            return
        self.ar_next = now + 0.1
        objs = [{"k": o["k"], "t": o.get("type"), "lane": o["lane"], "z": round(o["z"], 2)}
                for o in r.objs if not o["dead"] and -2 < o["z"] < 60]
        self.send({"type": "run_state", "data": {
            "lanes": r.lanes, "lane": r.lane, "lane_x": round(r.lane_x, 3),
            "height": round(r.height, 3), "sliding": r.sliding,
            "score": r.score, "coins": r.coins, "dist": round(r.dist, 1),
            "speed": round(r.speed, 2), "powerup": r.active, "over": r.over,
            "grace": r.grace > 0, "objs": objs}})

    def finish_run(self):
        r = self.run
        res = self.cm.save_score(self.state, r.score)         # guests: never saved
        prog = self.cm.record_run(self.state, r.score, r.dist / 1000.0, r.coins,
                                  when=time.strftime("%Y-%m-%d %H:%M"))
        self.last_result = {"score": r.score, "best": res["best"], "new_best": res["new_best"],
                            "km": r.dist / 1000.0, "guest": self.ident == "guest",
                            "name": self.profile.get("display_name", ""),
                            "runs": prog["runs_played"] if prog else None,
                            "total_km": prog["total_km"] if prog else None}
        r.reported = True
        self.export_gaze_run()
        self.request("GAME_OVER")

    # ---- gesture guide
    def practice(self, card_id, gesture):
        self.guide_done.add(card_id)
        self.cm.record_guide_step(self.state, card_id)       # remembered for next time (players only)
        self.play("confirm")
        if card_id == "hold_x":
            self.guide_back_at = time.time() + 0.9        # hold X returns to the menu

    # ---- settings
    def load_cameras(self):
        """Cameras found by camera_picker.py (content/cameras.json). Without
        that file, offer the first three indices so the row still works."""
        try:
            with open(os.path.join(self.cm.dir, "cameras.json"), encoding="utf-8") as f:
                found = json.load(f).get("cameras", [])
            cams = [{"index": c["index"], "label": str(c.get("label") or f"Camera {c['index'] + 1}")}
                    for c in found if isinstance(c, dict) and isinstance(c.get("index"), int)]
        except (OSError, ValueError, AttributeError):
            cams = []
        return cams or [{"index": i, "label": f"Camera {i + 1}"} for i in range(3)]

    def camera_label(self, index):
        for c in self.cameras:
            if c["index"] == index:
                return c["label"]
        return f"Camera {index + 1}"

    def use_machine_camera(self, settings):
        if self.camera_index is not None and isinstance(settings, dict):
            settings["camera_index"] = self.camera_index
            settings["camera"] = self.camera_label(self.camera_index)

    def begin_settings(self):
        self.draft = copy.deepcopy(self.active_settings)
        self.greeting_draft = self.cm.get_main_menu_greeting(self.state)
        self.dirty = False

    def adjust_setting(self, d):
        opts = self.content["options"]
        if not (0 <= self.focus < len(opts)):
            return
        o = opts[self.focus]
        key, kind = o["key"], o["kind"]
        if kind == "level":
            v = self.draft.get(key, o["min"]) + d * o["step"]
            self.draft[key] = round(max(o["min"], min(o["max"], v)), 3)
        elif kind == "choice":
            ch = o["choices"]
            cur = self.draft.get(key)
            i = ch.index(cur) if cur in ch else 0
            i = (i + d) % len(ch)
            self.draft[key] = ch[i]
            self.draft["camera_index"] = i
        elif kind == "camera":
            indices = [c["index"] for c in self.cameras]
            cur = self.draft.get("camera_index", 0)
            i = indices.index(cur) if cur in indices else 0
            self.draft["camera_index"] = indices[(i + d) % len(indices)]
            self.draft[key] = self.camera_label(self.draft["camera_index"])
        elif kind == "toggle":
            self.draft[key] = d > 0          # lean right = ON, lean left = OFF
        elif kind == "greeting":
            if self.ident == "guest":
                return
            choices = list(self.cm.main_menu_greeting_styles().values())
            i = choices.index(self.greeting_draft) if self.greeting_draft in choices else 0
            self.greeting_draft = choices[(i + d) % len(choices)]
        self.dirty = True
        self.sfx.play("select", self.draft.get("volume", self.vol()))

    def save_settings(self):
        n = self.content["notes"]
        # Vision re-sends held signs. Keep successful CRUD feedback visible
        # until the player makes another edit or the toast expires.
        if not self.dirty and self.toast and self.toast["title"].startswith("Greeting "):
            return
        previous_greeting = self.cm.get_main_menu_greeting(self.state)
        greeting_changed = self.ident != "guest" and self.greeting_draft != previous_greeting
        if self.ident != "guest":
            if greeting_changed:
                stored = self.cm.save_settings(self.state, self.draft, menu_greeting=self.greeting_draft)
            else:
                stored = self.cm.save_settings(self.state, self.draft)
            if not stored:
                self.set_toast("Save failed", n["save_failed"], 3.0)
                return                     # keep the draft available for retry

        self.active_settings = copy.deepcopy(self.draft)
        self.send(msg_settings(self.active_settings))
        self.dirty = False
        self.play("save")
        if greeting_changed:
            if self.greeting_draft is None:
                self.set_toast("Greeting deleted", n["greeting_deleted"], 3.0)
            elif previous_greeting is None:
                self.set_toast("Greeting created", n["greeting_created"], 3.0)
            else:
                self.set_toast("Greeting updated", n["greeting_updated"], 3.0)
        else:
            self.set_toast("Settings saved", n["saved_guest"] if self.ident == "guest" else n["saved_profile"], 2.4)

    def fmt_setting(self, o, v):
        f = o.get("format")
        if o["kind"] == "toggle":
            return "Enabled" if v else "Disabled"
        if o["kind"] == "choice":
            return str(v)
        if o["kind"] == "camera":
            return self.camera_label(self.draft.get("camera_index", 0))
        if f == "level3":
            return "Low" if v < 0.34 else "Medium" if v < 0.67 else "High"
        if f == "seconds":
            return f"{v:.1f} sec"
        if f == "percent":
            return f"{int(round(v * 100))}%"
        return str(v)

    # ------------------------------------------------------------- update
    def update(self, dt):
        now = time.time()
        self.t += dt
        if self.local:
            self.local.tick(dt)
            if self.x_held:                   # hold the X key = repeating hold_x
                self.x_timer -= dt
                if self.x_timer <= 0:
                    self.x_timer = 0.5
                    self.inbox.put({"type": "gesture", "gesture": "hold_x", "repeat": True})
        if self.toast and now - self.toast["t0"] > self.toast["dur"]:
            self.toast = None
        if self.face_wait_until is not None and now >= self.face_wait_until and self.context == "PLAYER_MODE":
            st = self.face.get("status")
            why = "Face not recognised" if st == "unknown" else "No face match yet"
            self.face_fallback(why)
        self.update_adaptation(now)
        ctx = self.context
        self.update_gaze(dt)
        self.update_gaze_cursor(now)
        if ctx == "PLAYING" and self.run is not None and not self.run.over:
            self.run.update(dt)
            self.consume_run_events()
            self.emit_run_state(force=self.run.over)
            if self.run.over and not getattr(self.run, "reported", False):
                self.finish_run()
        elif ctx == "QUIT_CONFIRM":
            p = self.content["params"]
            if self.quit_last_hold is None:
                if now - self.quit_enter > p["entry_grace"]:
                    self.go_back()                              # nobody crossed arms
            elif now - self.quit_last_hold > p["cancel_after_idle"]:
                self.go_back()                                  # X released: cancel
            else:
                self.quit_remaining -= dt
                if self.quit_remaining <= 0:
                    self.running = False                        # exit the game
        elif ctx == "GAZE_CALIBRATION" and self.gaze_cal_done_at and now >= self.gaze_cal_done_at:
            self.gaze_cal_done_at = None
            self.request("MAIN_MENU")                           # good calibration: continue
        elif ctx == "GESTURE_GUIDE" and self.guide_back_at and now >= self.guide_back_at:
            self.guide_back_at = None
            self.request("MAIN_MENU")
        # TRACKING_LOST: nothing updates -> the run stays frozen.

    # -------------------------------------------------------------- input
    def handle_events(self):
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                self.running = False
            elif e.type == pygame.KEYDOWN:
                if e.key == pygame.K_F11:
                    pygame.display.toggle_fullscreen()
                elif e.key == pygame.K_F1:
                    self.show_help = not self.show_help
                elif e.key == pygame.K_F2 and self.gaze_enabled:
                    self.request("GAZE_CALIBRATION")            # (re)calibrate gaze
                elif e.key == pygame.K_F3:
                    self.toggle_heatmap()                       # live heatmap overlay
                elif e.key == pygame.K_F4:
                    self.gaze_rec.reset()
                    self.set_toast("Gaze heatmap reset", "New heatmap session started", 1.5)
                elif e.key == pygame.K_F6:
                    self.cycle_time_preview()
                elif self.keys_enabled:
                    self.fake_key(e.key, True)
            elif e.type == pygame.KEYUP and self.keys_enabled and e.key == pygame.K_x:
                self.x_held = False

    # ---- day / night
    def day_hour(self):
        if self.preview_step >= 0:
            return tod.PREVIEW_HOURS[self.preview_step]
        if self.clock_override is not None:
            return self.clock_override
        return tod.hour_of()

    def cycle_time_preview(self):
        """F6: step through dawn, morning, afternoon, evening, night, then back to the clock."""
        self.preview_step += 1
        if self.preview_step >= len(tod.PREVIEW_HOURS):
            self.preview_step = -1
        hour = self.day_hour()
        if self.preview_step >= 0:
            self.set_toast(f"Time of day: {tod.phase(hour)['label']}",
                           f"Preview at {tod.clock_text(hour)} (F6 = next)", 2.5)
        else:
            source = "--time" if self.clock_override is not None else "the laptop clock"
            self.set_toast(f"Time of day: {tod.phase(hour)['label']}",
                           f"Following {source} again ({tod.clock_text(hour)})", 2.5)

    def sky_surface(self, w, h, hour):
        """Sky gradient with sun or moon and stars, cached per 5 minutes of game time."""
        th = self.theme
        w, h = int(w), int(h)
        key = (int(hour * 12), th.bg, th.accent)
        hit = self.sky_cache.get((w, h))
        if hit and hit[0] == key:
            return hit[1]
        sk = tod.sky(hour, th.bg, mix(th.bg, th.accent, .2))
        surf = pygame.Surface((w, h))
        for y in range(h):
            pygame.draw.line(surf, mix(sk["top"], sk["horizon"], y / max(1, h - 1)), (0, y), (w, y))
        if sk["stars"] > 0:
            rng = random.Random(7)
            for _ in range(w * h // 2600):
                x, y = rng.randrange(w), rng.randrange(int(h * .8))
                c = mix(mix(sk["top"], sk["horizon"], y / h), WHITE, sk["stars"] * rng.uniform(.35, .9))
                pygame.draw.circle(surf, c, (x, y), rng.choice((1, 1, 2)))
        body = sk["sun"] or sk["moon"]
        p, elev = body
        cx, cy = int(w * (.08 + .84 * p)), int(h - 20 - (h - 70) * elev)
        rad = max(14, h // 9)
        if sk["sun"]:
            glow = pygame.Surface((rad * 6, rad * 6), pygame.SRCALPHA)
            for k in range(6, 0, -1):
                pygame.draw.circle(glow, (255, 214, 140, 16), (rad * 3, rad * 3), int(rad * (1 + k * .32)))
            surf.blit(glow, (cx - rad * 3, cy - rad * 3))
            pygame.draw.circle(surf, mix((255, 236, 170), (255, 150, 90), 1 - min(1, elev * 2.2)), (cx, cy), rad)
        else:
            pygame.draw.circle(surf, (236, 236, 250), (cx, cy), rad)
            behind = mix(sk["top"], sk["horizon"], cy / h)
            pygame.draw.circle(surf, behind, (cx + rad // 2, cy - rad // 4), rad)   # crescent
        self.sky_cache[(w, h)] = (key, surf)
        return surf

    def building_colors(self, sk, base):
        """Night = theme silhouette; day = hazy blue-grey lit by the sky."""
        day = mix((54, 62, 96), sk["horizon"], .3)
        return mix(base, day, sk["light"] * .85)

    def draw_lit_windows(self, s, rect, seed, amount):
        """Warm windows after dark (amount 0..1)."""
        if amount <= 0:
            return
        col = mix(mix(self.theme.bg, self.theme.accent, .1), (255, 210, 130), amount)
        for row, y in enumerate(range(rect.y + 18, rect.bottom - 16, 30)):
            for c, x in enumerate(range(rect.x + 14, rect.right - 20, 24)):
                if (seed * 7 + row * 3 + c * 5) % 4 == 0:
                    pygame.draw.rect(s, col, (x, y, 10, 14))

    def fake_key(self, key, down):
        if key in GESTURE_KEYS:
            self.inbox.put({"type": "gesture", "gesture": GESTURE_KEYS[key], "repeat": False})
        elif key == pygame.K_x:
            self.x_held = True
            self.x_timer = 0.5
            self.inbox.put({"type": "gesture", "gesture": "hold_x", "repeat": False})
        elif self.local:
            if key == pygame.K_t:
                self.local.toggle_tracking()
            elif key == pygame.K_b:
                self.local.send(msg_mode("bluetooth"))
            elif key == pygame.K_g:
                self.local.send(msg_mode("guest"))
            elif key == pygame.K_u:
                u = self.local.toggle_fake_user()
                self.set_toast("Fake Bluetooth user", u or "none (device not found)", 1.5)
            elif key == pygame.K_c:
                self.local.skip_calibration()
            elif key == pygame.K_f:
                self.local.fake_face()
                self.set_toast("Fake face", "user_01 recognised", 1.2)
            elif key == pygame.K_m:
                self.set_toast("Fake expression", self.local.cycle_fake_expression(), 1.2)

    # --------------------------------------------------------------- main
    def run_loop(self):
        if not self.local:
            self.net.start()
        else:
            self.local.start()
        while self.running:
            dt = min(self.clock.tick(FPS) / 1000.0, 0.05)
            self.handle_events()
            self.drain_inbox()
            self.update(dt)
            self.draw()
        if not self.local:
            self.net.stop()
        try:
            if self.context not in ("TRACKING_LOST", "GAZE_CALIBRATION", "CALIBRATION"):
                self.snapshots[self.context] = self.canvas.copy()
            for path in self.gaze_rec.export_contexts(self.snapshots):
                print(f"[game] gaze heatmap saved: {path}")
        except Exception as exc:                                  # never block quitting
            print(f"[game] could not export menu heatmaps: {exc}")
        self.gaze_rec.close()
        pygame.quit()

    # ======================================================================
    # DRAWING
    # ======================================================================
    def draw(self):
        s = self.canvas
        ctx = self.context
        fn = {
            "CALIBRATION": self.draw_calibration, "MAIN_MENU": self.draw_main_menu,
            "GESTURE_GUIDE": self.draw_guide, "PLAYER_MODE": self.draw_player_mode,
            "PLAYING": self.draw_playing, "PAUSED": self.draw_paused,
            "GAME_OVER": self.draw_game_over, "SETTINGS": self.draw_settings,
            "QUIT_CONFIRM": self.draw_quit, "TRACKING_LOST": self.draw_tracking_lost,
            "BT_REGISTER": self.draw_bt_register, "FACE_ENROLL": self.draw_face_enroll,
            "GAZE_CALIBRATION": self.draw_gaze_calibration,
        }.get(ctx, self.draw_main_menu)
        fn(s)
        if self.show_heatmap:
            self.draw_live_heatmap(s)
        self.draw_overlays(s)
        win = pygame.display.get_surface()
        ww, wh = win.get_size()
        sc = min(ww / LW, wh / LH)
        w, h = int(LW * sc), int(LH * sc)
        if (w, h) == (LW, LH):
            win.blit(s, (0, 0))
        else:
            win.fill((0, 0, 0))
            win.blit(pygame.transform.smoothscale(s, (w, h)), ((ww - w) // 2, (wh - h) // 2))
        pygame.display.flip()

    def draw_overlays(self, s):
        th = self.theme
        if not self.connected:
            pill(s, (LW // 2, 30), "Connecting to hub…", th.accent2, th.panel, size=22, h=40,
                 anchor="midtop")
        if self.show_help and self.keys_enabled:
            r = pygame.Rect(0, 0, LW, 40)
            rrect(s, (0, LH - 44, LW, 44), (0, 0, 0, 170), 0)   # (fix: rect/colour were swapped)
            msg = ("NO-HUB TEST  1-4 fingers · O ok · X hold · Y thumbs up (pause) · P palm · J jump · S squat · ←/→ lean · "
                   "E object · T tracking · B/G mode · U fake user · F face · M expression · C calib · F1 hide")
            text(s, msg, 20, th.muted, (20, LH - 22), "midleft")
        if self.keys_enabled:
            text(s, f"{self.context} · {self.state.get('mode')} · {self.state.get('user')}",
                 18, th.dim, (LW - 20, LH - 22), "midright")

    # ---- shared pieces ------------------------------------------------
    def frame(self, s, status):
        th = self.theme
        s.fill(th.bg)
        rrect(s, (64, 56, 1792, 968), th.panel, 44, border=th.border, bw=2)
        rrect(s, (112, 92, 54, 54), th.panel2, 14, border=th.border)
        pygame.draw.lines(s, th.accent, False, [(125, 134), (139, 102), (153, 134)], 3)
        pygame.draw.line(s, th.accent2, (124, 124), (156, 120), 3)
        r = text(s, "AYA", 40, th.text, (182, 119), "midleft", bold=True, italic=True)
        text(s, "TLA", 40, th.accent, (r.right, 119), "midleft", bold=True, italic=True)
        if status:
            color = mix(th.accent, WHITE, 0.35)
            r = text(s, status, 22, color, (1808, 119), "midright", bold=True)
            pygame.draw.circle(s, color, (r.left - 16, 119), 5)

    def chips(self, s, hints, x, y, center=False):
        th = self.theme
        widths = []
        for h in hints:
            widths.append(Fonts.get(24, True).size(h["text"])[0] + 44 + 32)
        total = sum(widths) + 16 * (len(hints) - 1)
        if center:
            x = x - total // 2
        for h, w in zip(hints, widths):
            danger = h.get("tone") == "danger"
            col = th.accent2 if danger else mix(th.accent, WHITE, 0.3)
            bg = mix(th.bg, th.accent2 if danger else th.accent, 0.16)
            pill(s, (x, y), h["text"], col, bg, size=24, icon=h.get("icon"))
            x += w + 16

    def option_card(self, s, o, i, x, y, w, h, show_state=True):
        th = self.theme
        focused = (i == self.focus)
        rrect(s, (x, y, w, h), th.panel2 if focused else th.panel, 22,
              border=th.accent if focused else th.border, bw=3 if focused else 2)
        cy = y + h // 2
        rrect(s, (x + 24, cy - 36, 72, 72), mix(th.bg, th.accent, 0.22), 16)
        text(s, str(o.get("finger", i + 1)), 40, th.accent, (x + 60, cy), "center", bold=True)
        n = o.get("finger", i + 1)
        text(s, f"SHOW {n} FINGER{'S' if n > 1 else ''}", 20, th.muted, (x + 120, cy - 30), bold=True)
        text(s, o["label"], 44, th.text, (x + 120, cy + 6), "midleft", bold=True)
        if not show_state:
            return
        if focused:
            text(s, "PENDING", 22, th.accent, (x + w - 32, cy), "midright", bold=True)
        else:
            draw_icon(s, "arrow", x + w - 56, cy, 30, th.accent)

    # ---- CALIBRATION --------------------------------------------------
    def draw_calibration(self, s):
        th, c, cal = self.theme, self.content, self.calib
        self.frame(s, c["status"])
        rrect(s, (112, 200, 820, 760), th.panel2, 30)
        fr = pygame.Rect(232, 250, 580, 620)
        done = cal["progress"] >= 1.0
        dashed_poly(s, rrect_points(fr, 26), th.accent, 3)
        blocky_figure(s, fr.centerx, 540, 1.7, 0, th.avatar, th.accent2)
        text(s, c["frame_caption"], 22, th.muted, (fr.centerx, 915), "midtop", bold=True)
        ring = (800, 330)
        dot_ring(s, ring, 80, cal["progress"], th.accent, mix(th.panel2, th.bg, .5), n=60, dot=6)
        secs = cal["seconds_left"] if cal["seconds_left"] is not None else 0.0
        text(s, f"{secs:.1f}", 52, th.text, (ring[0], ring[1] - 6), "center", bold=True)
        text(s, "SECONDS", 18, th.muted, (ring[0], ring[1] + 34), "center", bold=True)
        x = 1010
        text(s, c["eyebrow"], 24, th.accent, (x, 330), bold=True)
        for i, ln in enumerate(wrap(c["title"], 58, 800, True)):
            text(s, ln, 58, th.text, (x, 380 + i * 70), bold=True)
        cx, cy = x, 590
        for chip in c["chips"]:
            ok = cal.get(chip["key"])
            lab = chip["ok"] if ok else chip["wait"]
            col = mix(th.accent, WHITE, .3) if ok else th.muted
            r = pill(s, (cx, cy), lab, col, th.panel2 if ok else th.panel, size=22,
                     icon="check" if ok else None)
            cx = r.right + 14
            if cx > 1700:
                cx, cy = x, cy + 60
        text(s, c["subtitle"], 32, th.muted, (x, 700))
        pygame.draw.rect(s, th.panel2, (x, 770, 800, 10), border_radius=5)
        pygame.draw.rect(s, th.accent, (x, 770, int(800 * cal["progress"]), 10), border_radius=5)
        text(s, c["footer"], 20, th.dim, (x, 810), bold=True)

    # ---- MAIN MENU ----------------------------------------------------
    def draw_main_menu(self, s):
        th, c = self.theme, self.content
        self.frame(s, c["status"])
        text(s, c["eyebrow"], 24, th.accent, (112, 268), bold=True)
        for i, ln in enumerate(c["title"].split("\n")):
            text(s, ln, 150, th.text, (104, 296 + i * 140), bold=True, italic=True)
        text(s, c["subtitle"], 32, th.muted, (112, 610))
        hour = self.day_hour()
        sk = tod.sky(hour, th.bg, mix(th.bg, th.accent, .2))
        night = max(0.0, min(1.0, (0.45 - sk["light"]) / 0.45))
        box = pygame.Rect(112, 668, 8 * 92 - 8, 272)
        s.blit(self.sky_surface(box.w, box.h, hour), box.topleft)
        heights = [150, 230, 120, 200, 260, 140, 200, 110]
        for i, hh in enumerate(heights):
            hh = int(hh * .72 * (1 + 0.06 * math.sin(self.t * 1.3 + i)))
            r = pygame.Rect(112 + i * 92, 940 - hh, 84, hh)
            rrect(s, r, self.building_colors(sk, mix(th.bg, th.accent, 0.10 + 0.04 * (i % 2))), 4,
                  border=self.building_colors(sk, th.border))
            self.draw_lit_windows(s, r, i, night)
        pygame.draw.rect(s, th.border, box, 2, border_radius=6)
        pygame.draw.line(s, th.accent, (112, 940), (112 + 8 * 92, 940), 2)
        ph = tod.phase(hour)
        pill(s, (box.right - 14, box.y + 14), f"{ph['label'].upper()} · {tod.clock_text(hour)}",
             WHITE, (*mix(th.bg, (0, 0, 0), .35), 210), size=20, h=40, anchor="topright")
        mx, my, mw, mh, step = MENU_CARD
        for i, o in enumerate(c["options"]):
            self.option_card(s, o, i, mx, my + i * step, mw, mh)
        self.chips(s, c["hints"], 1000, 880)
        if self.gaze_cursor:
            self.draw_gaze_cursor(s)

    # ---- GESTURE GUIDE ------------------------------------------------
    def draw_guide(self, s):
        th, c = self.theme, self.content
        self.frame(s, c["status"])
        text(s, c["eyebrow"], 24, th.accent, (112, 190), bold=True)
        text(s, c["title"], 64, th.text, (112, 224), bold=True)
        w, h, g = 405, 250, 24
        for i, card in enumerate(c["cards"]):
            x = 112 + (i % 4) * (w + g)
            y = 340 + (i // 4) * (h + g)
            done = card["id"] in self.guide_done
            rrect(s, (x, y, w, h), th.panel2 if done else th.panel, 24,
                  border=th.accent if done else th.border, bw=3 if done else 2)
            draw_icon(s, card["icon"], x + 62, y + 66, 64, th.accent, 4)
            if done:
                pill(s, (x + w - 20, y + 22), "Completed", mix(th.accent, WHITE, .3), th.panel2,
                     size=20, h=44, anchor="topright", icon="check")
            text(s, card["title"], 34, th.text, (x + 28, y + 140), bold=True)
            text(s, "→ " + card["text"], 26, th.muted, (x + 28, y + 192))
        by = 905
        rrect(s, (112, by, 1692, 96), mix(th.bg, th.accent, .14), 22)
        text(s, c["try_title"], 32, th.text, (144, by + 30), bold=True)
        text(s, c["subtitle"], 24, th.muted, (144, by + 66))
        lab = "Waiting for a gesture…"
        if self.last_gesture and time.time() - self.last_gesture[1] < 3.0:
            lab = self.gesture_text(self.last_gesture[0])
        pill(s, (1772, by + 48), lab, mix(th.accent, WHITE, .3), th.panel2, size=26, h=56,
             anchor="midright", icon="jump" if "Jump" in lab else None)

    # ---- PLAYER MODE --------------------------------------------------
    def draw_player_mode(self, s):
        th, c = self.theme, self.content
        self.frame(s, c["status"])
        text(s, c["eyebrow"], 24, th.accent, (112, 190), bold=True)
        text(s, c["title"], 64, th.text, (112, 224), bold=True)
        bt = c["bt_labels"]
        cards = [(112, 0), (1168, 1)]
        for x, i in cards:
            o = c["options"][i]
            focused = (self.focus == i)
            rect = pygame.Rect(x, 330, 640, 520)
            rrect(s, rect, th.panel2 if focused else th.panel, 30,
                  border=th.accent if focused else th.border, bw=3 if focused else 2)
            draw_icon(s, o["icon"], x + 80, 410, 70, th.accent, 4)
            if focused:
                st = bt["pending"]
                if i == 0 and self.bt_status:
                    st = bt.get(self.bt_status, bt["pending"])
                pill(s, (x + 610, 380), st, mix(th.accent, WHITE, .3), mix(th.bg, th.accent, .25),
                     size=22, h=46, anchor="topright")
            text(s, o["caption"], 22, th.accent, (x + 40, 500), bold=True)
            text(s, o["label"], 52, th.text, (x + 40, 535), bold=True)
            for k, ln in enumerate(wrap(o["text"], 30, 560)):
                text(s, ln, 30, th.muted, (x + 40, 615 + k * 40))
            if o.get("tag"):
                pill(s, (x + 40, 740), o["tag"], th.accent2, mix(th.bg, th.accent2, .18), size=22, h=46)
            fl = c.get("face_labels", {})
            if i == 0 and self.face_wait_until is not None:
                text(s, fl.get("waiting", "Looking for your face…"), 26, th.accent, (x + 40, 730), bold=True)
                a = self.t * 4
                for k in range(3):
                    pygame.draw.circle(s, th.accent, (x + 60 + k * 30, 790), 7 + 3 * math.sin(a + k))
            elif i == 0 and self.face.get("status") == "recognized" and not self.bt_status:
                nm = self.face.get("name") or self.face.get("user")
                text(s, fl.get("recognized", "Recognised: {name}").replace("{name}", str(nm)), 28, th.accent,
                     (x + 40, 720), bold=True)
                text(s, fl.get("recognized_hint", "OK sign to play as {name}").replace("{name}", str(nm))
                     + f"  ·  match {self.face['score']:.2f}", 22, th.muted, (x + 40, 760))
            elif i == 0 and self.face.get("status") == "unknown" and not self.bt_status:
                for k, ln in enumerate(wrap(fl.get("unknown", ""), 24, 560)):
                    text(s, ln, 24, th.accent2, (x + 40, 720 + k * 32))
            elif i == 0 and self.bt_status == "not_found":
                for k, ln in enumerate(wrap(bt["retry_hint"], 24, 560)):
                    text(s, ln, 24, th.accent2, (x + 40, 720 + k * 32))
            elif i == 0 and self.bt_status == "scanning":
                text(s, bt["scanning_hint"], 26, th.accent, (x + 40, 730), bold=True)
                a = self.t * 4
                for k in range(3):
                    pygame.draw.circle(s, th.accent, (x + 60 + k * 30, 790), 7 + 3 * math.sin(a + k))
            elif i == 0 and self.bt_status == "found":
                nm = self.profile.get("display_name", "")
                text(s, f"Welcome, {nm}!", 30, th.accent, (x + 40, 730), bold=True)
        lean = -1 if self.focus == 0 else 1
        blocky_figure(s, 960, 640, 1.15, lean * 0.8, th.avatar, th.accent2)
        draw_icon(s, "arrow_left", 820, 770, 34, th.accent)
        draw_icon(s, "arrow", 1100, 770, 34, th.accent)
        text(s, c["center_caption"], 22, th.muted, (960, 830), "midtop", bold=True)
        self.chips(s, c["hints"], 960, 900, center=True)

    # ---- BT REGISTER (hands-free device registration) ------------------
    def draw_bt_register(self, s):
        th, c = self.theme, self.content
        lab, reg = c["labels"], self.reg
        self.frame(s, c["status"])
        text(s, c["eyebrow"], 24, th.accent, (112, 190), bold=True)
        text(s, c["title"], 60, th.text, (112, 224), bold=True)
        # left: instructions with a phone next to a laptop
        rrect(s, (112, 330, 640, 520), th.panel2, 30, border=th.border)
        rrect(s, (222, 420, 220, 140), mix(th.bg, th.accent, .18), 14, border=th.accent, bw=3)
        pygame.draw.line(s, th.accent, (192, 572), (472, 572), 6)
        rrect(s, (520, 430, 80, 140), mix(th.bg, th.accent2, .2), 16, border=th.accent2, bw=3)
        draw_icon(s, "bluetooth", 560, 500, 46, th.accent2, 4)
        for k in range(3):                           # pulsing signal waves
            if (int(self.t * 3) + k) % 3:
                pygame.draw.arc(s, th.accent2, (470 - k * 22, 470 - k * 22, 60 + k * 44, 60 + k * 44),
                                2.4, 3.9, 3)
        for k, ln in enumerate(wrap(c["subtitle"], 28, 560)):
            text(s, ln, 28, th.muted, (152, 640 + k * 40))
        # right: up to 4 devices, strongest signal first
        devices = reg["devices"]
        if reg["result"]:
            r = reg["result"]
            text(s, lab["registered_as"].replace("{name}", r["name"] or r["id"]), 44, th.accent,
                 (840, 380), bold=True)
            if r.get("matched_by") == "mac":
                for k, ln in enumerate(wrap(lab["mac_note"], 26, 940)):
                    text(s, ln, 26, th.accent2, (840, 450 + k * 36))
            text(s, lab["starting"], 30, th.muted, (840, 560))
        elif reg["status"] in ("error", "timeout"):
            msg = lab["timeout"] if reg["status"] == "timeout" else lab["error"].replace("{message}", reg["message"])
            for k, ln in enumerate(wrap(msg, 30, 940)):
                text(s, ln, 30, th.accent2, (840, 380 + k * 42), bold=True)
        elif not devices:
            text(s, lab["searching"], 36, th.muted, (840, 380), bold=True)
            for k in range(3):
                pygame.draw.circle(s, th.accent, (860 + k * 34, 450), 8 + 3 * math.sin(self.t * 4 + k))
        else:
            for i, d in enumerate(devices):
                name = d.get("name") or f"{lab['unnamed']} …{d['address'][-5:]}"
                y = 330 + i * 130
                self.option_card(s, {"label": name[:22], "finger": i + 1}, i, 840, y, 960, 112,
                                 show_state=False)
                bars = max(0, min(4, (d["rssi"] + 95) // 10))       # -95 dBm .. -55 dBm
                for b in range(4):
                    col = th.accent if b < bars else th.border
                    pygame.draw.rect(s, col, (1712 + b * 16, y + 76 - b * 10, 10, 18 + b * 10))
                tags = [lab["nearest"]] if d["address"] == reg["nearest"] else []
                if d.get("paired"):
                    tags.append(lab["paired"])       # paired with this laptop: likely yours
                tag = " · ".join(tags)
                if d.get("registered"):
                    tag = lab["known"].replace("{id}", d["registered"])
                if tag:
                    pill(s, (1690, y + 36), tag, mix(th.accent, WHITE, .3), mix(th.bg, th.accent, .25),
                         size=20, h=40, anchor="topright")
            if reg["status"] == "registering":
                text(s, lab["registering"], 30, th.accent, (840, 860), bold=True)
        self.chips(s, c["hints"], 960, 900, center=True)

    # ---- FACE ENROL (consent + capture) ---------------------------------
    def draw_face_enroll(self, s):
        th, c, e = self.theme, self.content, self.enroll
        lab = c["labels"]
        self.frame(s, c["status"])
        text(s, c["eyebrow"], 24, th.accent, (112, 190), bold=True)
        text(s, c["title"], 60, th.text, (112, 224), bold=True)
        # left: consent and privacy notice (always visible)
        rrect(s, (112, 330, 760, 540), th.panel2, 30, border=th.border)
        text(s, lab["consent_title"], 30, th.accent, (152, 370), bold=True)
        y = 420
        for para in c["consent"]:
            for ln in wrap(para, 26, 680):
                text(s, ln, 26, th.muted, (152, y))
                y += 34
            y += 14
        # right: progress ring + status
        center = (1340, 560)
        prog = e["progress"] if e["phase"] in ("capturing", "done") else 0.0
        dot_ring(s, center, 190, prog, th.accent, mix(th.panel, th.bg, .4), n=72, dot=7)
        draw_icon(s, "person", center[0], center[1] - 20, 120, th.accent, 4)
        if e["phase"] == "consent":
            msg, col = lab["ask"], th.text
        elif e["phase"] == "capturing":
            msg, col = f"{int(prog * 100)}% · {e['message'] or lab['capturing']}", th.text
        elif e["phase"] == "done":
            msg, col = lab["done"].replace("{name}", e["name"] or ""), th.accent
        else:
            msg, col = lab["error"].replace("{message}", e["error"] or ""), th.accent2
        for k, ln in enumerate(wrap(msg, 30, 900)):
            text(s, ln, 30, col, (center[0], 790 + k * 40), "midtop", bold=True)
        hints = c["hints"] if e["phase"] == "consent" else [h for h in c["hints"] if h.get("icon") == "x"]
        self.chips(s, hints, 960, 930, center=True)

    def draw_adaptation_chips(self, s, lh):
        """Visible label for every active adaptation (expression, gaze, ...)."""
        th = self.theme
        if not self.expression_allowed():
            return
        x = 1210 if not lh else LW - 1210
        y = 62
        act = []
        if self.adapt.get("game_pace") == "assist":
            act.append(("Assist on: easing the pace", (120, 200, 255)))      # calm blue
        if self.adapt.get("encouragement") == "in_the_zone":
            act.append(("In the zone", th.accent))
        if self.motivation and time.time() < self.motivation["until"]:
            act.append((self.motivation["text"], th.accent2))
        for label, col in act:
            pill(s, (x, y), label, col, mix(th.bg, col, .22), size=22, h=44, anchor="midtop")
            y += 54
        label = "Expression adaptation on" if not act else f"Estimated expression: {self.expr['state']}"
        ty = y + 10 if not act else y + 4
        lw = Fonts.get(18, not act).size(label)[0]
        rrect(s, (x - lw // 2 - 12, ty - 4, lw + 24, 32), (*mix(th.bg, (0, 0, 0), .4), 200), 16)
        text(s, label, 18, th.muted, (x, ty), "midtop", bold=not act)

    # ---- PLAYING ------------------------------------------------------
    def proj(self, lane_f, z):
        sc = 1.0 / (1.0 + z / Z0)
        return ROAD_CX + (lane_f - 1) * LANE_W * sc, HORIZON + (FOOT_Y - HORIZON) * sc, sc

    def draw_scene(self, s):
        th, r = self.theme, self.run
        hour = self.day_hour()
        sk = tod.sky(hour, th.bg, mix(th.bg, th.accent, .2))
        s.fill(mix(th.bg, sk["horizon"], .10 * sk["light"]))
        s.blit(self.sky_surface(LW, HORIZON + 40, hour), (0, 0))
        night = max(0.0, min(1.0, (0.45 - sk["light"]) / 0.45))
        sway = (r.lane_x - 1) * -26 if r else 0
        for i, (x, w, h) in enumerate(self.skyline):
            rect = pygame.Rect(x + sway * (0.4 + (i % 3) * 0.3), HORIZON + 40 - h, w, h)
            body = self.building_colors(sk, mix(th.bg, th.accent, 0.07 + 0.03 * (i % 3)))
            rrect(s, rect, body, 4, border=self.building_colors(sk, mix(th.bg, th.accent, .16)))
            if night > 0:
                self.draw_lit_windows(s, rect, i, night)
            else:
                for k in range(3):
                    pygame.draw.line(s, mix(body, WHITE, .18), (rect.x + 20, rect.y + 30 + k * 34),
                                     (rect.right - 20, rect.y + 30 + k * 34), 3)
        # road
        left = [self.proj(-0.5, z)[:2] for z in (200, 60, 20, 6, 0, -1.4)]
        right = [self.proj(2.5, z)[:2] for z in (200, 60, 20, 6, 0, -1.4)]
        pygame.draw.polygon(s, mix(th.bg, th.accent, .11), left + right[::-1])
        pygame.draw.lines(s, th.accent, False, left, 3)
        pygame.draw.lines(s, th.accent, False, right, 3)
        off = (r.dist % 5.0) if r else 0.0
        for lf in (0.5, 1.5):
            z = -off
            while z < 90:
                a, b = self.proj(lf, max(z, -1.2)), self.proj(lf, z + 2.4)
                pygame.draw.line(s, mix(th.accent, WHITE, .35), a[:2], b[:2], max(2, int(7 * a[2])))
                z += 5.0
        if r is None:
            return
        for o in sorted(r.objs, key=lambda q: -q["z"]):
            self.draw_obj(s, o)
        # player
        px, py, _ = self.proj(r.lane_x, 0)
        foot = py - r.height * 170
        pygame.draw.ellipse(s, mix(th.bg, (0, 0, 0), .5), (px - 60, py - 12, 120, 26))
        pose = "jump" if r.height > 0.02 else "slide" if r.sliding else "run"
        if r.active == "shield":
            ring = pygame.Surface((300, 300), pygame.SRCALPHA)
            pygame.draw.circle(ring, (*th.accent, 55), (150, 150), 130)
            pygame.draw.circle(ring, (*th.accent, 200), (150, 150), 130, 4)
            s.blit(ring, (px - 150, foot - 160))
        runner(s, px, foot, 1.0, pose, r.t if not r.over else 0, th.avatar, th.accent2)

    def draw_obj(self, s, o):
        th = self.theme
        x, y, sc = self.proj(o["lane"], o["z"])
        if sc > 1.6 or o["z"] < -3:
            return
        if o["k"] == "obstacle":
            pink = th.accent2
            if o["type"] == "barrier":
                r = pygame.Rect(0, 0, 230 * sc, 90 * sc)
                r.midbottom = (x, y)
            elif o["type"] == "overhead":
                r = pygame.Rect(0, 0, 260 * sc, 100 * sc)
                r.midbottom = (x, y - 120 * sc)
                for dx in (-0.45, 0.45):
                    pygame.draw.line(s, pink, (x + dx * 260 * sc, r.bottom), (x + dx * 260 * sc, y), max(2, int(5 * sc)))
            else:
                r = pygame.Rect(0, 0, 250 * sc, 230 * sc)
                r.midbottom = (x, y)
            rrect(s, r, (*pink, 70), max(3, int(10 * sc)), border=pink, bw=max(2, int(4 * sc)))
            if o["type"] == "block":
                pygame.draw.line(s, pink, r.topleft, r.bottomright, max(2, int(4 * sc)))
                pygame.draw.line(s, pink, r.topright, r.bottomleft, max(2, int(4 * sc)))
            else:
                for k in range(1, 5):
                    px = r.x + r.w * k / 5
                    pygame.draw.line(s, pink, (px, r.bottom), (px + r.h * .5, r.top), max(2, int(3 * sc)))
        elif o["k"] == "coin":
            rad = max(3, int(24 * sc))
            pygame.draw.circle(s, th.gold, (x, y - 50 * sc), rad)
            pygame.draw.circle(s, mix(th.gold, (0, 0, 0), .35), (x, y - 50 * sc), rad, max(2, int(3 * sc)))
        elif o["k"] == "power":
            rad = max(6, int(40 * sc))
            pygame.draw.circle(s, mix(th.bg, th.accent, .3), (x, y - 70 * sc), rad)
            pygame.draw.circle(s, th.accent, (x, y - 70 * sc), rad, max(2, int(4 * sc)))
            draw_icon(s, "object", x, y - 70 * sc, rad * 1.3, th.accent, max(2, int(3 * sc)))

    def hud_box(self, s, x, y, w, h, label, value, hot=False, vsize=52, alpha=1.0, focus=False):
        """alpha < 1 fades the panel (gaze-adaptive HUD); focus highlights the
        panel the player is looking at. alpha=1, focus=False = original look."""
        th = self.theme
        target = s
        if alpha < 0.99 or focus:
            pad = 8
            target = pygame.Surface((w + 2 * pad, h + 2 * pad), pygame.SRCALPHA)
            ox, oy = x - pad, y - pad
            x, y = pad, pad
        rrect(target, (x, y, w, h), (*mix(th.bg, (0, 0, 0), .4), 235), 22,
              border=th.accent if (hot or focus) else th.border, bw=4 if focus else (3 if hot else 2))
        if focus:
            pygame.draw.rect(target, th.accent2, (x - 6, y - 6, w + 12, h + 12), width=3, border_radius=26)
        text(target, label, 20, th.accent if (hot or focus) else th.muted, (x + 26, y + 22), bold=True)
        text(target, value, vsize, th.text, (x + 26, y + 52), bold=True)
        if target is not s:
            target.set_alpha(int(255 * max(0.0, min(1.0, alpha))))
            s.blit(target, (ox, oy))

    def draw_playing(self, s):
        th, r, c = self.theme, self.run, self.content
        self.draw_scene(s)
        if r is None:
            return
        if r.assist_level > 0.01:                       # cool tint while assist is active
            tint = pygame.Surface((LW, LH), pygame.SRCALPHA)
            tint.fill((60, 140, 255, int(28 * r.assist_level)))
            s.blit(tint, (0, 0))
        L = c["labels"]
        lh = self.active_settings.get("left_handed", False)   # mirror the HUD

        def X(x, w):
            return LW - x - w if lh else x

        # Gaze-adaptive HUD (default alpha 1 / no focus = the original HUD).
        clean = getattr(self, "_clean_frame", False)
        hv = self.adapt.get("hud_visibility", {}) if (self.gaze_adapt_active() and not clean) else {}
        a, fp = hv.get("alpha", 1.0), hv.get("focus")
        self.hud_box(s, X(60, 300), 50, 300, 126, L["score"], f"{r.score:,}", alpha=a, focus=fp == "score")
        self.hud_box(s, X(380, 300), 50, 300, 126, L["distance"], f"{r.dist / 1000:.1f} KM",
                     alpha=a, focus=fp == "distance")
        self.hud_box(s, X(700, 260), 50, 260, 126, L["coins"], f"× {r.coins}", alpha=a, focus=fp == "coins")
        if r.active:
            pv = f"{r.powerup_label(r.active)} · {max(0, math.ceil(r.active_left)):02d}s"
        elif r.stored:
            pv = f"{r.powerup_label(r.stored)} · {L['ready']}"
        else:
            pv = L["none"]
        self.hud_box(s, X(1460, 400), 50, 400, 126, L["powerup"], pv, hot=bool(r.active or r.stored), vsize=44,
                     alpha=max(a, 0.8) if (r.active or r.stored) else a, focus=fp == "powerup")
        self.draw_adaptation_chips(s, lh)
        # gesture toast
        bx = X(60, 560)
        if self.toast:
            rrect(s, (bx, 900, 560, 112), (*mix(th.bg, (0, 0, 0), .4), 235), 22, border=th.border)
            draw_icon(s, "jump", bx + 62, 956, 54, th.accent, 4)
            text(s, self.toast["title"], 34, th.text, (bx + 120, 934), bold=True)
            text(s, self.toast["sub"], 24, th.muted, (bx + 120, 976))
        # live tracking box: the player's camera view with the three lanes
        tx, ty, tw, tbh = hud_rects(lh)["live"]
        rrect(s, (tx, ty, tw, tbh), (*mix(th.bg, (0, 0, 0), .4), 235), 22, border=th.border)
        text(s, L["live"], 20, th.accent, (tx + 20, ty + 18), bold=True)
        view = pygame.Rect(tx + 20, ty + 52, tw - 40, 180)
        self.draw_camera_view(s, view, r, alpha=a)
        strong = self.tracking_strong
        text(s, L["strong"] if strong else L["lost"], 22, th.accent if strong else th.accent2,
             (tx + 20, view.bottom + 16), bold=True)
        lg = self.last_gesture[0] if self.last_gesture else "—"
        text(s, f"Last: {lg}", 20, th.muted, (tx + 20, view.bottom + 50))
        if r.grace > 0:
            text(s, L["get_ready"], 96, th.text, (LW // 2, 460), "center", bold=True, italic=True)
        if clean:
            return
        if self.gaze_adapt.cue_visible and self.adapt.get("attention_cue"):
            self.draw_attention_cue(s)
        self.draw_gaze_badge(s, tx)

    # ---- GAZE (Phase IV) ----------------------------------------------
    def mouse_canvas_pos(self):
        """Mouse position as a normalised canvas point (letterbox aware)."""
        win = pygame.display.get_surface()
        ww, wh = win.get_size()
        sc = min(ww / LW, wh / LH)
        ox, oy = (ww - LW * sc) / 2, (wh - LH * sc) / 2
        mx, my = pygame.mouse.get_pos()
        return ((mx - ox) / (LW * sc), (my - oy) / (LH * sc))

    def gaze_ready(self):
        """Vision offers gaze (status heard in the last 5 s) and it is not off."""
        st = self.gaze_status
        return self.gaze_enabled and bool(st.get("available")) and time.time() - st["t"] < 5.0

    def gaze_adapt_active(self):
        st = self.gaze_status
        return (self.gaze_enabled and self.gaze_adapt.enabled and bool(st.get("adapt_ok"))
                and bool(st.get("calibrated")))

    def on_gaze(self, m):
        g = {"valid": bool(m.get("valid")), "conf": float(m.get("conf") or 0.0), "t": time.time()}
        if g["valid"]:
            g["x"], g["y"] = float(m.get("x", 0.5)), float(m.get("y", 0.5))
        self.gaze = g
        if self.context in ("TRACKING_LOST", "GAZE_CALIBRATION", "CALIBRATION"):
            return
        lh = self.active_settings.get("left_handed", False)
        zone = classify_zone(g["x"], g["y"], lh) if g["valid"] else "unknown"
        if self.context != "PLAYING":
            zone = "screen" if g["valid"] else "unknown"
        self.gaze_rec.add(time.time(), self.context, g, zone, self.gaze_adapt.cue is not None,
                          self.gaze_source)

    def on_gaze_calibration(self, m):
        gc = self.gaze_cal
        if m.get("done"):
            gc.update({"phase": "done" if m.get("ok") else "failed", "result": m, "target": None})
            if m.get("ok"):
                err = m.get("validation_error", m.get("cv_error"))
                self.gaze_rec.set_calibration(m.get("quality"), err)
                if m.get("simulated") or self.mouse_gaze:
                    self.gaze_status.update({"calibrated": True, "quality": m.get("quality"),
                                             "adapt_ok": bool(m.get("adapt_ok")),
                                             "validation_error": m.get("validation_error")})
                self.play("save")
                if self.context == "GAZE_CALIBRATION":
                    self.gaze_cal_done_at = time.time() + 6.0      # auto-continue
            else:
                self.play("hit")
            return
        if self.context != "GAZE_CALIBRATION":
            return
        if gc.get("index") != m.get("index"):
            self.play("select")                                    # next dot
        gc.update({"phase": m.get("phase"), "target": m.get("target"), "index": m.get("index", 0),
                   "total": m.get("total", 0), "progress": m.get("progress", 0.0),
                   "face": bool(m.get("face")), "kind": m.get("kind")})

    def update_gaze(self, dt):
        now = time.time()
        if self.mouse_gaze and now - self.last_mouse_gaze >= 1 / 15:
            self.last_mouse_gaze = now
            x, y = self.mouse_canvas_pos()
            inside = pygame.mouse.get_focused()
            self.on_gaze({"type": "gaze", "valid": inside, "conf": 1.0 if inside else 0.0, "x": x, "y": y})
        if self.gaze.get("valid") and now - self.gaze.get("t", 0) > 0.6:
            self.gaze = {"valid": False, "conf": 0.0, "t": now}     # stream stopped
        if self.context == "PLAYING" and self.run is not None and not self.run.over and self.run.grace <= 0:
            self.gaze_adapt.update(time.monotonic(), self.gaze, self.run,
                                   self.active_settings.get("left_handed", False),
                                   allowed=self.gaze_adapt_active(), dt=dt)
        self.adapt.tick()

    def export_gaze_run(self):
        """End of a run: heatmap PNG + summary JSON (experiment evidence)."""
        self.gaze_adapt.finish(time.monotonic(), "crashed" if (self.run and self.run.over) else "run_end")
        ev = self.gaze_adapt.events
        lat = [e["returned"] for e in ev if "returned" in e]
        extra = {
            "score": self.run.score if self.run else None,
            "distance_m": round(self.run.dist, 1) if self.run else None,
            "run_seconds": round(self.run.t, 2) if self.run else None,
            "adaptation_active": self.gaze_adapt_active(),
            "attention_cues": len(ev),
            "attention_cues_shown": sum(1 for e in ev if e.get("shown")),
            "cue_return_latency_mean_s": round(sum(lat) / len(lat), 3) if lat else None,
            "cue_outcomes": {o: sum(1 for e in ev if e.get("outcome") == o)
                             for o in ("returned", "passed", "timeout", "crashed", "run_end")},
            "cue_events": ev,
            "adaptation_log": [list(x) for x in self.adapt.log[-300:]],
        }
        try:
            path = self.gaze_rec.export_run(self.clean_playing_frame(), extra)
            if path:
                print(f"[game] gaze heatmap saved: {path}")
        except Exception as exc:                 # export must never break the game
            print(f"[game] could not export gaze heatmap: {exc}")

    def clean_playing_frame(self):
        """The PLAYING screen without help bar, cue or heatmap (heatmap background)."""
        bg = pygame.Surface((LW, LH))
        self._clean_frame = True
        try:
            self.draw_playing(bg)
        finally:
            self._clean_frame = False
        return bg

    def draw_attention_cue(self, s):
        """Gaze-contingent cue: pulse on the hazard lane + badge at the gaze."""
        th, cue = self.theme, self.gaze_adapt.cue
        pulse = 0.5 + 0.5 * math.sin(self.t * 12)
        lane = cue["lane"]
        top, bot = self.proj(lane, 22), self.proj(lane, 0.5)
        poly = [(top[0] - LANE_W * top[2] * .5, top[1]), (top[0] + LANE_W * top[2] * .5, top[1]),
                (bot[0] + LANE_W * bot[2] * .5, bot[1]), (bot[0] - LANE_W * bot[2] * .5, bot[1])]
        lay = pygame.Surface((LW, LH), pygame.SRCALPHA)
        pygame.draw.polygon(lay, (*th.accent2, int(40 + 60 * pulse)), poly)
        pygame.draw.polygon(lay, (*th.accent2, 230), poly, 5)
        s.blit(lay, (0, 0))
        gx, gy = cue["gaze"]
        bx = int(min(max(gx, 0.12), 0.88) * LW)
        by = int(min(max(gy, 0.10), 0.80) * LH) + 70
        r = pill(s, (bx, by), "EYES ON THE ROAD", WHITE, mix(th.bg, th.accent2, .75), size=30, h=62,
                 anchor="midtop", border=th.accent2)
        hx = self.proj(lane, 8)[0]
        pygame.draw.line(s, th.accent2, r.midbottom, (hx, self.proj(lane, 8)[1]), 4)

    def camera_image(self):
        """Latest camera_preview as a surface, or None if missing / older than 1.5 s."""
        p = self.cam_preview
        if not p or time.time() - p["at"] > 1.5:
            return None
        if self.cam_surface_src is not p["jpg"]:
            self.cam_surface_src = p["jpg"]
            try:
                data = base64.b64decode(p["jpg"], validate=True)
                self.cam_surface = pygame.image.load(io.BytesIO(data), "preview.jpg").convert()
            except (binascii.Error, ValueError, pygame.error):
                self.cam_surface = None
        return self.cam_surface

    def draw_camera_view(self, s, view, r, alpha=1.0):
        """Mirrored camera image split into the three lanes vision uses
        (left / middle / right third), with the player's current third lit.
        Without an image (setting off, no vision) the old avatar figure is shown."""
        th = self.theme
        rrect(s, view, mix(th.bg, th.accent, .12), 14)
        img = self.camera_image() if self.active_settings.get("camera_view", True) else None
        if img is None:
            blocky_figure(s, view.centerx, view.bottom - 40, .5, (r.lane_x - 1) * .6, th.avatar, th.accent2)
            return
        iw, ih = img.get_size()
        sc = min(view.w / iw, view.h / ih)
        pic = pygame.transform.smoothscale(img, (max(1, int(iw * sc)), max(1, int(ih * sc))))
        area = pic.get_rect(center=view.center)
        pic.set_alpha(int(255 * max(0.35, alpha)))
        s.blit(pic, area)
        zone = {"zone_left": 0, "zone_center": 1, "zone_right": 2}.get(self.zone)
        if zone is None:
            zone = max(0, min(2, int(round(r.lane_x))))
        third = area.w / 3
        hl = pygame.Surface((int(third), area.h), pygame.SRCALPHA)
        hl.fill((*th.accent, 60))
        s.blit(hl, (area.x + int(zone * third), area.y))
        pygame.draw.rect(s, th.accent, (area.x + int(zone * third), area.y, int(third), area.h), 3)
        for k in (1, 2):
            x = area.x + int(k * third)
            pygame.draw.line(s, WHITE, (x, area.y), (x, area.bottom - 1), 2)
        for k, lab in enumerate(("L", "M", "R")):
            text(s, lab, 18, WHITE if k == zone else th.muted,
                 (area.x + int((k + .5) * third), area.bottom - 6), "midbottom", bold=True)

    def draw_gaze_badge(self, s, tx):
        """Short gaze status in the live tracking box header (no coordinates)."""
        if not self.gaze_enabled or not self.gaze_status.get("available"):
            return
        th = self.theme
        if not self.gaze_status.get("calibrated"):
            label, col = "GAZE: CALIBRATE (F2)", th.muted
        elif not self.gaze_adapt_active():
            label, col = "GAZE: RECORDING", th.muted
        elif self.gaze.get("valid"):
            label, col = "GAZE: ADAPTIVE", th.accent
        else:
            label, col = "GAZE: SEARCHING", th.muted
        _, ty, tw, th_ = hud_rects()["live"]
        text(s, label, 15, col, (tx + tw - 20, ty + th_ - 26), "topright", bold=True)   # beside "Last: ..."

    def draw_live_heatmap(self, s):
        """F3: live heatmap of the current run (or screen) for demonstrations."""
        from gaze_heatmap import density, colormap, sigma_for
        import numpy as np
        if self.context == "PLAYING":
            samples = self.gaze_rec.run_samples
        else:
            samples = self.gaze_rec.context_samples.get(self.context, [])
        now = time.time()
        if getattr(self, "_hm_cache_t", 0) < now - 0.5:         # recompute twice a second
            self._hm_cache_t = now
            d = density(samples[-3000:], sigma_for(self.gaze_rec.calib_error))
            if d.any():
                layer = pygame.Surface((d.shape[1], d.shape[0]), pygame.SRCALPHA)
                pygame.surfarray.pixels3d(layer)[:] = colormap(d).transpose(1, 0, 2)
                al = (np.clip(d * 1.4, 0, 1) * 170).astype(np.uint8)
                al[d < 0.04] = 0
                pygame.surfarray.pixels_alpha(layer)[:] = al.T
                self._hm_cache = pygame.transform.smoothscale(layer, (LW, LH))
            else:
                self._hm_cache = None
        if getattr(self, "_hm_cache", None) is not None:
            s.blit(self._hm_cache, (0, 0))
        g = self.gaze
        if g.get("valid"):
            pygame.draw.circle(s, (255, 255, 255), (int(g["x"] * LW), int(g["y"] * LH)), 18, 3)
        sim = " (SIMULATED: mouse)" if self.mouse_gaze else ""
        pill(s, (LW // 2, 1000), f"LIVE GAZE HEATMAP{sim} · two closed circles (Main Menu) = hide",
             WHITE,
             (0, 0, 0, 200), size=22, h=44, anchor="midtop")

    def draw_gaze_calibration(self, s):
        th, c, gc = self.theme, self.content, self.gaze_cal
        s.fill(mix(th.bg, (0, 0, 0), .3))
        phase = gc.get("phase")
        if phase in ("settle", "collect") and gc.get("target"):
            tx, ty = int(gc["target"][0] * LW), int(gc["target"][1] * LH)
            prog = gc.get("progress", 0.0)
            if phase == "settle":                     # ring shrinks onto the dot
                rad = int(70 - 46 * min(1.0, prog * 1.8))
                pygame.draw.circle(s, th.accent, (tx, ty), rad, 4)
            else:
                pygame.draw.circle(s, th.accent2, (tx, ty), 26)
            pygame.draw.circle(s, WHITE, (tx, ty), 7)
            tag = "VALIDATION" if gc.get("kind") == "validate" else "CALIBRATION"
            text(s, f"{tag} · DOT {min(gc['index'] + 1, gc['total'])} OF {gc['total']}", 24, th.muted,
                 (LW // 2, LH // 2 + 200 if ty < LH * 0.7 else LH // 2 - 230), "center", bold=True)
            if not gc.get("face"):
                text(s, c["labels"]["no_face"], 30, th.accent2, (LW // 2, LH // 2 + 250), "center", bold=True)
            return
        # intro / result panel
        rrect(s, (360, 220, 1200, 640), th.panel, 36, border=th.border)
        text(s, c["eyebrow"], 24, th.accent, (440, 280), bold=True)
        res = gc.get("result")
        if phase in ("done", "failed") and res:
            if res.get("ok"):
                title = c["labels"]["done_title"]
                err = res.get("validation_error", res.get("cv_error"))
                sub = c["labels"]["done_sub"].format(quality=res.get("quality", "?").upper(),
                                                     err=f"{err * 100:.0f}", px=res.get("error_px", "?"))
                note = c["labels"]["adapt_on"] if res.get("adapt_ok") else c["labels"]["adapt_off"]
            else:
                title, sub, note = c["labels"]["failed_title"], res.get("reason", ""), c["labels"]["failed_sub"]
            text(s, title, 60, th.text, (440, 320), bold=True)
            for i, ln in enumerate(wrap(sub, 32, 1040)):
                text(s, ln, 32, th.muted, (440, 420 + i * 42))
            for i, ln in enumerate(wrap(note, 26, 1040)):
                text(s, ln, 26, th.accent if res.get("adapt_ok") else th.accent2, (440, 540 + i * 36))
            if self.gaze_cal_done_at:
                left = max(0, int(self.gaze_cal_done_at - time.time()) + 1)
                text(s, c["labels"]["continue_in"].format(s=left), 24, th.dim, (440, 700), bold=True)
            self.chips(s, c["hints"], LW // 2, 780, center=True)
        else:
            text(s, c["title"], 56, th.text, (440, 320), bold=True)
            for i, ln in enumerate(wrap(c["subtitle"], 32, 1040)):
                text(s, ln, 32, th.muted, (440, 420 + i * 44))
            text(s, c["labels"]["starting"], 26, th.accent, (440, 640), bold=True)

    # ---- PAUSED -------------------------------------------------------
    def draw_paused(self, s):
        th, c = self.theme, self.content
        self.draw_scene(s)
        rrect(s, (0, 0, LW, LH), (4, 4, 10, 215), 0)
        rrect(s, (380, 200, 1160, 700), (*mix(th.bg, (0, 0, 0), .5), 245), 36, border=th.border)
        text(s, c["status"], 22, mix(th.accent, WHITE, .35), (1808, 119), "midright", bold=True)
        text(s, c["eyebrow"], 22, th.accent, (430, 250), bold=True)
        text(s, c["title"], 56, th.text, (430, 282), bold=True)
        for i, o in enumerate(c["options"]):
            self.option_card(s, o, i, 430, 380 + i * 110, 640, 98)
        for k, sc in enumerate(c["side_cards"]):
            x = 1100 + k * 214
            rrect(s, (x, 440, 200, 250), th.panel, 24, border=th.border)
            draw_icon(s, sc["icon"], x + 100, 520, 72, th.accent2 if sc["icon"] == "x" else th.accent, 4)
            text(s, sc["title"], 30, th.text, (x + 100, 600), "center", bold=True)
            text(s, sc["text"], 22, th.muted, (x + 100, 645), "center")
        self.chips(s, c["hints"], 960, 800, center=True)

    # ---- GAME OVER ----------------------------------------------------
    def draw_game_over(self, s):
        th, c = self.theme, self.content
        self.frame(s, c["status"])
        res = self.last_result or {"score": 0, "best": None, "new_best": False, "km": 0.0, "guest": True}
        L = c["labels"]
        text(s, c["eyebrow"], 24, th.accent, (LW // 2, 215), "midtop", bold=True)
        text(s, f"{res['score']:,}", 250, th.text, (LW // 2, 390), "center", bold=True, italic=True)
        tag = L["final"] + (" · " + L["new_best"] if res["new_best"] else "")
        text(s, tag, 26, th.accent2, (LW // 2, 520), "midtop", bold=True)
        best = f"{res['best']:,}" if res["best"] is not None else "—"
        text(s, L["best"], 22, th.muted, (790, 590), bold=True)
        text(s, best, 46, th.text, (790, 620), bold=True)
        pygame.draw.line(s, th.border, (960, 590), (960, 670), 2)
        text(s, L["distance"], 22, th.muted, (1020, 590), bold=True)
        text(s, f"{res['km']:.1f} KM", 46, th.text, (1020, 620), bold=True)
        note = L["guest_note"] if res["guest"] else L["saved_note"]
        if res.get("runs"):
            note += f"  Run {res['runs']} · {res['total_km']:.1f} km in total."
        text(s, note, 22, th.dim, (LW // 2, 700), "midtop")
        for i, card in enumerate(c["cards"]):
            x = 150 + i * 580
            rrect(s, (x, 770, 540, 200), th.panel, 26, border=th.border)
            draw_icon(s, card["icon"], x + 52, 825, 46, th.accent2 if card["icon"] == "x" else th.accent, 3)
            text(s, card["gesture"], 24, th.muted, (x + 92, 825), "midleft")
            text(s, "→ " + card["result"], 44, th.text, (x + 34, 890), bold=True)

    # ---- SETTINGS -----------------------------------------------------
    def draw_settings(self, s):
        th, c = self.theme, self.content
        self.frame(s, c["status"])
        text(s, c["eyebrow"], 24, th.accent, (112, 262), bold=True)
        text(s, c["title"], 84, th.text, (112, 296), bold=True)
        for i, ln in enumerate(wrap(c["subtitle"], 30, 520)):
            text(s, ln, 30, th.muted, (112, 410 + i * 40))
        pts = [(112, 526), (160, 526), (200, 490), (240, 565), (280, 515), (330, 515)]
        pygame.draw.lines(s, th.accent, False, pts, 3)
        help_y = 590
        for ln in wrap(c["help"], 24, 520):
            text(s, ln, 24, th.muted, (112, help_y))
            help_y += 30
        greeting_help = c["greeting_guest_help"] if self.ident == "guest" else c["greeting_help"]
        for ln in wrap(greeting_help, 24, 520):
            text(s, ln, 24, th.accent2, (112, help_y + 10))
            help_y += 30
        who = self.profile.get("display_name", "Guest")
        lab = f"Saving to {who}" if self.ident != "guest" else "Guest · this session only"
        pill(s, (112, 800), lab, mix(th.accent, WHITE, .3), th.panel2, size=22, h=44)
        if self.dirty:
            pill(s, (112, 856), c["unsaved"], th.accent2, mix(th.bg, th.accent2, .18), size=20, h=40)
        y = 185
        x, w = 700, 1104
        for i, o in enumerate(c["options"]):
            h = 118 if o["kind"] == "level" else 88
            focused = (i == self.focus)
            rrect(s, (x, y, w, h), th.panel2 if focused else th.panel, 22,
                  border=th.accent if focused else th.border, bw=3 if focused else 2)
            v = self.draft.get(o["key"])
            rrect(s, (x + 22, y + 24, 44, 44), mix(th.bg, th.accent, .22), 12)
            unavailable = o["kind"] == "greeting" and self.ident == "guest"
            text(s, "–" if unavailable else str(o["finger"]), 26, th.muted if unavailable else th.accent,
                 (x + 44, y + 46), "center", bold=True)
            text(s, o["label"], 34, th.text, (x + 88, y + 46), "midleft", bold=True)
            if o["kind"] == "toggle":
                on = bool(v)
                text(s, "Enabled" if on else "Disabled", 24, th.muted, (x + w - 150, y + 46), "midright")
                sw = pygame.Rect(x + w - 128, y + 22, 96, 48)
                rrect(s, sw, th.accent if on else mix(th.bg, th.accent, .2), 24)
                pygame.draw.circle(s, WHITE, (sw.right - 24 if on else sw.left + 24, sw.centery), 18)
            elif o["kind"] == "greeting":
                styles = self.cm.main_menu_greeting_styles()
                label = next((name for name, value in styles.items() if value == self.greeting_draft), "Custom greeting")
                if self.ident == "guest":
                    text(s, c["greeting_guest_label"], 26, th.muted, (x + w - 32, y + 46), "midright")
                else:
                    text(s, label, 30, mix(th.accent, WHITE, .25), (x + w - 32, y + 46), "midright")
            else:
                text(s, self.fmt_setting(o, v), 32, mix(th.accent, WHITE, .25), (x + w - 32, y + 46), "midright")
            if o["kind"] == "level":
                frac = (v - o["min"]) / (o["max"] - o["min"])
                tx0, tx1 = x + 28, x + w - 120
                pygame.draw.rect(s, mix(th.bg, th.accent, .15), (tx0, y + 92, tx1 - tx0, 10), border_radius=5)
                pygame.draw.rect(s, th.accent, (tx0, y + 92, int((tx1 - tx0) * frac), 10), border_radius=5)
                pygame.draw.rect(s, WHITE, (tx0 + (tx1 - tx0) * frac - 5, y + 84, 10, 26), border_radius=3)
                text(s, f"{int(frac * 100)}%", 22, th.muted, (x + w - 32, y + 97), "midright")
            y += h + 12
        self.chips(s, c["hints"], x, 884)
        if self.toast:
            rrect(s, (560, 944, 800, 64), th.panel2, 32, border=th.accent)
            text(s, f"{self.toast['title']} · {self.toast['sub']}", 24, th.text, (960, 976), "center", bold=True)

    # ---- QUIT CONFIRM -------------------------------------------------
    def draw_quit(self, s):
        th, c = self.theme, self.content
        self.frame(s, c["status"])
        total = c["params"]["seconds"]
        started = self.quit_last_hold is not None
        rem = max(0.0, self.quit_remaining)
        center = (960, 440)
        dot_ring(s, center, 190, rem / total, th.accent2, mix(th.panel, th.bg, .4), n=72, dot=7)
        draw_icon(s, "x", center[0], center[1] - 80, 54, th.accent2, 4)
        n = max(1, math.ceil(rem))
        text(s, f"{n:02d}", 130, th.text, (center[0], center[1] + 10), "center", bold=True)
        text(s, "SECONDS", 22, th.muted, (center[0], center[1] + 90), "center", bold=True)
        text(s, c["eyebrow"], 24, th.accent2, (960, 680), "midtop", bold=True)
        title = c["title"].replace("{n}", str(n)).replace("{seconds_word}", "second" if n == 1 else "seconds")
        text(s, title, 58, th.text, (960, 724), "midtop", bold=True)
        text(s, c["subtitle"] if started else c["waiting"], 30, th.muted, (960, 806), "midtop")

    # ---- TRACKING LOST ------------------------------------------------
    def draw_tracking_lost(self, s):
        th, c = self.theme, self.content
        self.frame(s, c["status"])
        fr = pygame.Rect(790, 250, 340, 400)
        dashed_poly(s, rrect_points(fr, 26), th.accent2, 3)
        blocky_figure(s, 960, 470, 1.1, 0, mix(th.muted, th.bg, .3), th.accent2)
        sy = fr.y + 40 + int((math.sin(self.t * 2.2) * .5 + .5) * (fr.h - 80))
        pygame.draw.line(s, th.accent2, (fr.x - 24, sy), (fr.right + 24, sy), 4)
        text(s, c["eyebrow"], 24, th.accent2, (960, 700), "midtop", bold=True)
        text(s, c["title"], 68, th.text, (960, 745), "midtop", bold=True)
        text(s, c["subtitle"], 34, th.muted, (960, 835), "midtop")
        pill(s, (960, 910), c["chip"], th.accent2, mix(th.bg, th.accent2, .18), size=24, h=52, anchor="midtop")


def main():
    ap = argparse.ArgumentParser(description="AYATLA game process")
    ap.add_argument("--host", default=HUB_HOST)
    ap.add_argument("--port", type=int, default=HUB_PORT)
    ap.add_argument("--no-hub", action="store_true", help="play alone with keyboard fakes")
    ap.add_argument("--keys", action="store_true", help="enable keyboard fakes while connected to a hub")
    ap.add_argument("--no-adapt", action="store_true", help="turn off expression-based adaptation")
    ap.add_argument("--no-gaze", action="store_true", help="ignore gaze completely")
    ap.add_argument("--gaze-adaptation", choices=("on", "off"), default="on",
                    help="gaze-adaptive HUD on (default) or off = baseline (gaze still recorded)")
    ap.add_argument("--participant", default=None, help="participant id used in the gaze log names")
    ap.add_argument("--mouse-gaze", action="store_true",
                    help="SIMULATE gaze with the mouse (testing/demo without a camera)")
    ap.add_argument("--time", default=None, metavar="HH:MM",
                    help="day/night demo: pretend it is this time (default: the laptop clock)")
    args = ap.parse_args()
    Game(args).run_loop()


if __name__ == "__main__":
    main()

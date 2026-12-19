"""
camera_picker.py - "which camera should AYATLA use?" window shown at start-up.

run_ayatla.py runs this BEFORE the hub and vision start, so no other process
holds a camera yet. It finds every camera OpenCV can open (same default
backend as vision.py), shows a live preview of each one and lets the player
pick with the keyboard or the mouse:

    mouse           click a preview to select it, click it again (or the
                    button) to use it
    keyboard        Left/Right/Up/Down or Tab, number keys 1-9,
                    Enter/Space = use the selected camera
                    R = search again, Esc = cancel (AYATLA does not start)

The result is written to content/cameras.json:

    {"selected": 1,
     "cameras": [{"index": 0, "label": "Camera 1", "width": 640, "height": 480}, ...]}

The game reads that list for its Settings screen (Camera row), so the camera
can be changed later without restarting.

Exit codes: 0 = a camera was chosen, 3 = cancelled.

    python camera_picker.py              show the picker
    python camera_picker.py --list       just print the cameras found
"""

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")

import cv2
import pygame

BASE_DIR = Path(__file__).resolve().parent
CAMERAS_FILE = BASE_DIR / "content" / "cameras.json"
MAX_INDEX = 6               # indices 0..5 are probed
MISSES_BEFORE_STOP = 2      # stop after this many missing indices in a row
EXIT_CHOSEN, EXIT_CANCELLED = 0, 3

W, H = 1180, 720
BG = (11, 11, 20)
PANEL = (22, 22, 38)
TEXT = (238, 238, 248)
MUTED = (150, 150, 175)
ACCENT = (140, 140, 255)
ACCENT2 = (232, 123, 208)


def camera_label(index):
    return f"Camera {index + 1}"


def load_saved():
    try:
        data = json.loads(CAMERAS_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_selection(selected, cameras):
    data = {
        "selected": int(selected),
        "cameras": [{"index": c.index, "label": camera_label(c.index),
                     "width": c.width, "height": c.height} for c in cameras],
        "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    CAMERAS_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = CAMERAS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, CAMERAS_FILE)


class Camera:
    """One opened camera with a background thread keeping the latest frame."""

    def __init__(self, index, cap, frame):
        self.index = index
        self.cap = cap
        self.height, self.width = frame.shape[:2]
        self.frame = frame
        self.lock = threading.Lock()
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            ok, frame = self.cap.read()
            if ok and frame is not None:
                with self.lock:
                    self.frame = frame
            else:
                time.sleep(0.05)

    def latest(self):
        with self.lock:
            return self.frame

    def release(self):
        self.running = False
        self.thread.join(timeout=1.0)
        self.cap.release()


def open_camera(index):
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        cap.release()
        return None
    frame = None
    for _ in range(5):                  # some cameras return a few empty frames first
        ok, frame = cap.read()
        if ok and frame is not None:
            return Camera(index, cap, frame)
    cap.release()
    return None


class Scanner:
    """Probes camera indices in the background so the window stays responsive."""

    def __init__(self):
        self.cameras = []
        self.done = False
        self.lock = threading.Lock()
        threading.Thread(target=self._scan, daemon=True).start()

    def _scan(self):
        misses = 0
        for index in range(MAX_INDEX):
            cam = open_camera(index)
            if cam is None:
                misses += 1
                if misses >= MISSES_BEFORE_STOP:
                    break
                continue
            misses = 0
            with self.lock:
                self.cameras.append(cam)
        self.done = True

    def found(self):
        with self.lock:
            return list(self.cameras)

    def release(self):
        while not self.done:
            time.sleep(0.05)
        for cam in self.found():
            cam.release()


def frame_surface(frame, size):
    """BGR camera frame -> mirrored pygame surface letterboxed into size."""
    fh, fw = frame.shape[:2]
    scale = min(size[0] / fw, size[1] / fh)
    w, h = max(1, int(fw * scale)), max(1, int(fh * scale))
    small = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
    small = cv2.cvtColor(cv2.flip(small, 1), cv2.COLOR_BGR2RGB)
    return pygame.image.frombytes(small.tobytes(), (w, h), "RGB")


class Picker:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("AYATLA - choose a camera")
        self.screen = pygame.display.set_mode((W, H))
        self.clock = pygame.time.Clock()
        self.fonts = {}
        self.preferred = load_saved().get("selected", 0)
        self.scanner = Scanner()
        self.selected = 0
        self.picked_preferred = False
        self.tiles = []
        self.button = pygame.Rect(0, 0, 0, 0)
        self.retry_button = pygame.Rect(0, 0, 0, 0)

    def font(self, size, bold=False):
        key = (size, bold)
        if key not in self.fonts:
            self.fonts[key] = pygame.font.SysFont("segoeui,arial,helvetica", size, bold=bold)
        return self.fonts[key]

    def text(self, s, size, color, pos, anchor="topleft", bold=False):
        surf = self.font(size, bold).render(s, True, color)
        rect = surf.get_rect(**{anchor: pos})
        self.screen.blit(surf, rect)
        return rect

    def rescan(self):
        self.scanner.release()
        self.scanner = Scanner()
        self.selected = 0
        self.picked_preferred = False

    # ---- layout ----------------------------------------------------------
    def layout(self, n):
        cols = 1 if n <= 1 else 2 if n in (2, 4) else 3
        rows = max(1, (n + cols - 1) // cols)
        area = pygame.Rect(60, 150, W - 120, H - 150 - 120)
        gap = 24
        tw = (area.w - gap * (cols - 1)) // cols
        th = (area.h - gap * (rows - 1)) // rows
        tw = min(tw, int(th * 16 / 9) + 20)
        total_w = cols * tw + gap * (cols - 1)
        x0 = area.x + (area.w - total_w) // 2
        tiles = []
        for i in range(n):
            r, c = divmod(i, cols)
            tiles.append(pygame.Rect(x0 + c * (tw + gap), area.y + r * (th + gap), tw, th))
        return tiles, cols

    # ---- input -----------------------------------------------------------
    def handle(self, event, cams):
        """Returns 'use', 'cancel' or None."""
        if event.type == pygame.QUIT:
            return "cancel"
        n = len(cams)
        if event.type == pygame.KEYDOWN:
            k = event.key
            if k == pygame.K_ESCAPE:
                return "cancel"
            if k in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
                return "use" if n or self.scanner.done else None
            if k == pygame.K_r:
                self.rescan()
                return None
            if n:
                cols = self.layout(n)[1]
                step = {pygame.K_LEFT: -1, pygame.K_RIGHT: 1, pygame.K_UP: -cols,
                        pygame.K_DOWN: cols, pygame.K_TAB: 1}.get(k)
                if step is not None:
                    if k == pygame.K_TAB and event.mod & pygame.KMOD_SHIFT:
                        step = -1
                    self.selected = (self.selected + step) % n
                elif pygame.K_1 <= k <= pygame.K_9 and k - pygame.K_1 < n:
                    self.selected = k - pygame.K_1
                elif pygame.K_KP1 <= k <= pygame.K_KP9 and k - pygame.K_KP1 < n:
                    self.selected = k - pygame.K_KP1
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.button.collidepoint(event.pos):
                return "use" if n or self.scanner.done else None
            if self.retry_button.collidepoint(event.pos):
                self.rescan()
                return None
            for i, rect in enumerate(self.tiles):
                if rect.collidepoint(event.pos):
                    if i == self.selected:
                        return "use"
                    self.selected = i
        return None

    # ---- drawing ---------------------------------------------------------
    def draw(self, cams, t):
        s = self.screen
        s.fill(BG)
        self.text("AYATLA  ·  RUN THE CITY", 20, ACCENT2, (60, 40), bold=True)
        self.text("Which camera should AYATLA use?", 40, TEXT, (60, 66), bold=True)
        self.text("Click a preview or use the arrow / number keys. You can change it later in Settings.",
                  20, MUTED, (60, 116))

        self.tiles, _ = self.layout(len(cams))
        for i, (cam, rect) in enumerate(zip(cams, self.tiles)):
            sel = i == self.selected
            pygame.draw.rect(s, PANEL, rect, border_radius=18)
            inner = rect.inflate(-24, -70)
            inner.y = rect.y + 12
            img = frame_surface(cam.latest(), inner.size)
            s.blit(img, img.get_rect(center=inner.center))
            label = f"{i + 1}   {camera_label(cam.index)}"
            self.text(label, 24, TEXT if sel else MUTED, (rect.x + 18, rect.bottom - 46), bold=True)
            self.text(f"{cam.width}×{cam.height}", 18, MUTED, (rect.right - 18, rect.bottom - 42), "topright")
            if sel:
                pygame.draw.rect(s, ACCENT, rect, 4, border_radius=18)

        if not cams:
            msg = ("Looking for cameras..." + "." * (int(t * 2) % 3)) if not self.scanner.done \
                else "No camera found. Plug one in and press R to search again."
            self.text(msg, 30, TEXT, (W // 2, H // 2 - 30), "center", bold=True)
        elif not self.scanner.done:
            self.text("still searching for more cameras...", 18, MUTED, (W - 60, 120), "topright")

        y = H - 92
        if cams:
            label = f"Use {camera_label(cams[self.selected].index)}   (Enter)"
        elif self.scanner.done:
            label = "Continue without a camera   (Enter)"
        else:
            label = "Please wait..."
        bw = self.font(26, True).size(label)[0] + 64
        self.button = pygame.Rect(W - 60 - bw, y, bw, 60)
        pygame.draw.rect(s, ACCENT if (cams or self.scanner.done) else PANEL, self.button, border_radius=30)
        self.text(label, 26, BG if (cams or self.scanner.done) else MUTED, self.button.center, "center", bold=True)

        rw = self.font(22).size("Search again (R)")[0] + 48
        self.retry_button = pygame.Rect(60, y + 6, rw, 48)
        pygame.draw.rect(s, MUTED, self.retry_button, 2, border_radius=24)
        self.text("Search again (R)", 22, TEXT, self.retry_button.center, "center")
        self.text("Esc = cancel", 18, MUTED, (self.retry_button.right + 24, y + 18))
        pygame.display.flip()

    def run(self):
        start = time.time()
        result = None
        while result is None:
            cams = self.scanner.found()
            if cams and not self.picked_preferred:
                for i, cam in enumerate(cams):
                    if cam.index == self.preferred:
                        self.selected = i
                        self.picked_preferred = True
            self.selected = min(self.selected, max(0, len(cams) - 1))
            for event in pygame.event.get():
                result = self.handle(event, cams) or result
            if result is None:
                self.draw(cams, time.time() - start)
                self.clock.tick(30)

        cams = self.scanner.found()
        chosen = cams[self.selected].index if (result == "use" and cams) else 0
        self.scanner.release()             # free every camera before vision opens one
        pygame.quit()
        if result == "cancel":
            print("[picker] cancelled")
            return EXIT_CANCELLED
        save_selection(chosen, cams)
        print(f"[picker] using {camera_label(chosen)} (index {chosen})")
        return EXIT_CHOSEN


def list_cameras():
    scanner = Scanner()
    while not scanner.done:
        time.sleep(0.05)
    cams = scanner.found()
    for cam in cams:
        print(f"{camera_label(cam.index)}: index {cam.index}, {cam.width}x{cam.height}")
    if not cams:
        print("no camera found")
    scanner.release()


def main():
    ap = argparse.ArgumentParser(description="Choose the camera AYATLA uses")
    ap.add_argument("--list", action="store_true", help="print the cameras found and exit")
    args = ap.parse_args()
    if args.list:
        list_cameras()
        return EXIT_CHOSEN
    return Picker().run()


if __name__ == "__main__":
    sys.exit(main())

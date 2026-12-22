"""
run_ayatla.py - start the whole AYATLA system with ONE command.

    python run_ayatla.py                  camera picker, then hub + vision + bluetooth + game
    python run_ayatla.py --camera 1       start with camera index 1 (no picker)
    python run_ayatla.py --no-camera-picker   reuse the camera chosen last time
    python run_ayatla.py --time 21:30     day/night demo: pretend it is 21:30
    python run_ayatla.py --no-bluetooth   skip the Bluetooth process
    python run_ayatla.py --enable-object  turn on the object power-up in vision
    python run_ayatla.py --keys           game also accepts keyboard fakes (testing)
    python run_ayatla.py --verbose        also show MediaPipe / pygame start-up noise
    python run_ayatla.py --no-gaze        turn webcam gaze tracking off
    python run_ayatla.py --gaze-adaptation off   record gaze, but no gaze-adaptive UI
                                          (baseline condition for experiments)
    python run_ayatla.py --participant P03       label the gaze logs (experiments)
    python run_ayatla.py --experiment P01       hands-vs-object experiment (instead of the game)
    python run_ayatla.py --ar-lan         AR on a SECOND laptop: the hub also accepts the Unity
                                          AR viewer from the local network (read-only run feed)

(or double-click AYATLA.bat)

What it does
------------
0. Opens camera_picker.py so the player chooses a camera (keyboard or mouse).
   The choice is the starting camera; it can be changed later in Settings.
1. Starts hub.py and waits until it is listening (the hub is the source of
   truth, so everyone else should find it on their first try).
2. Starts vision.py, bluetooth_id.py and game.py with the same Python.
3. Shows the output of all four processes in this one console, each line
   tagged [hub] / [vision] / [bt] / [game], and writes full logs to logs/.
4. Keeps them running together:
     * the player quits the game (Quit screen or closing the window)
           -> everything is shut down
     * any process CRASHES -> it is restarted after 2 s (the hub keeps the
       state, and the clients reconnect to it by themselves). A process that
       keeps crashing is given up after MAX_RESTARTS tries.
     * Ctrl+C here -> everything is shut down
Only the standard library is used.
"""

import argparse
import json
import os
import socket
import subprocess
import sys
import threading
import time

from common import HOST, PORT

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(BASE_DIR, "logs")
CAMERAS_FILE = os.path.join(BASE_DIR, "content", "cameras.json")
PICKER_CANCELLED = 3       # camera_picker.py exit code when the player cancels

# The project's own virtual environment (.venv) has the pinned MediaPipe that
# vision.py needs; fall back to the Python running this launcher.
VENV_PYTHON = os.path.join(BASE_DIR, ".venv", "Scripts" if os.name == "nt" else "bin",
                           "python.exe" if os.name == "nt" else "python")
PYTHON = VENV_PYTHON if os.path.exists(VENV_PYTHON) else sys.executable

HUB_READY_TIMEOUT = 10.0   # seconds to wait for "Listening on ..." from the hub
RESTART_DELAY = 2.0        # seconds before restarting a crashed process
MAX_RESTARTS = 3           # crashes allowed per process within RESTART_WINDOW
RESTART_WINDOW = 60.0
STOP_TIMEOUT = 3.0         # seconds a process gets to exit before it is killed

# Harmless start-up chatter from MediaPipe / TensorFlow Lite / pygame, and the
# hub's log of every calibration message (10 per second). It still goes into
# logs/, it is just hidden from the console.
NOISE = ("W0000", "I0000", "WARNING: All log messages before absl",
         "INFO: Created TensorFlow Lite", "WARNING: Logging before InitGoogle",
         "pkg_resources", "from pkg_resources import", "pygame 2.",
         "Hello from the pygame community", "'type': 'calibration'",
         "'type': 'gaze'")

# ANSI colours for the tags (violet / pink accents like the UI).
COLORS = {"hub": "\033[96m", "vision": "\033[95m", "bt": "\033[94m", "game": "\033[38;5;213m",
          "ayatla": "\033[97m"}
RESET = "\033[0m"
print_lock = threading.Lock()


def say(tag, text):
    with print_lock:
        print(f"{COLORS.get(tag, '')}[{tag:>6}]{RESET} {text}", flush=True)


def saved_camera():
    """Camera chosen last time (content/cameras.json), or 0."""
    try:
        with open(CAMERAS_FILE, encoding="utf-8") as f:
            selected = json.load(f).get("selected", 0)
        return selected if isinstance(selected, int) and selected >= 0 else 0
    except (OSError, ValueError, AttributeError):
        return 0


def pick_camera():
    """Show camera_picker.py. Returns the chosen index, or None if cancelled."""
    say("ayatla", "choose a camera in the window that just opened...")
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    code = subprocess.call([PYTHON, "-u", os.path.join(BASE_DIR, "camera_picker.py")],
                           cwd=BASE_DIR, env=env)
    if code == PICKER_CANCELLED:
        return None
    if code != 0:
        say("ayatla", f"camera picker failed (code {code}); using the last camera")
    return saved_camera()


def port_in_use():
    """True if something already accepts connections on the hub port."""
    try:
        with socket.create_connection((HOST, PORT), timeout=0.5):
            return True
    except OSError:
        return False


class Managed:
    """One child process: start, stream its output, restart, stop."""

    def __init__(self, tag, script, args=(), ready_text=None, verbose=False):
        self.tag = tag
        self.cmd = [PYTHON, "-u", os.path.join(BASE_DIR, script), *args]
        self.ready_text = ready_text          # line that means "I'm ready"
        self.ready = threading.Event()
        self.verbose = verbose
        self.proc = None
        self.crashes = []                     # times of recent crashes
        self.gave_up = False
        self.log = open(os.path.join(LOG_DIR, f"{tag}.log"), "a", encoding="utf-8")

    def start(self):
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        self.ready.clear()
        self.log.write(f"\n===== started {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
        self.proc = subprocess.Popen(
            self.cmd, cwd=BASE_DIR, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,      # one merged stream
            text=True, encoding="utf-8", errors="replace", bufsize=1)
        threading.Thread(target=self._pump, args=(self.proc,), daemon=True).start()
        say("ayatla", f"started {self.tag} (pid {self.proc.pid})")

    def _pump(self, proc):
        """Copy the child's output to the log file and (filtered) to the console."""
        for line in proc.stdout:
            line = line.rstrip()
            self.log.write(line + "\n")
            self.log.flush()
            if self.ready_text and self.ready_text in line:
                self.ready.set()
            if line and (self.verbose or not any(n in line for n in NOISE)):
                say(self.tag, line)

    def running(self):
        return self.proc is not None and self.proc.poll() is None

    def exit_code(self):
        return None if self.proc is None else self.proc.poll()

    def note_crash(self):
        """Remember a crash; return False if it crashed too often to retry."""
        now = time.monotonic()
        self.crashes = [t for t in self.crashes if now - t < RESTART_WINDOW] + [now]
        return len(self.crashes) <= MAX_RESTARTS

    def stop(self):
        if self.running():
            self.proc.terminate()
            try:
                self.proc.wait(timeout=STOP_TIMEOUT)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.log.close()


def main():
    ap = argparse.ArgumentParser(description="Start the whole AYATLA system")
    ap.add_argument("--camera", type=int, default=None,
                    help="start with this camera index (skips the camera picker)")
    ap.add_argument("--no-camera-picker", action="store_true",
                    help="skip the camera picker and reuse the last chosen camera")
    ap.add_argument("--lean-view", action="store_true",
                    help="vision: start with the lean debug window (lane lines + squat/jump line only); "
                         "both thumbs up toggles it while running")
    ap.add_argument("--yolo-every", type=int, default=3, metavar="N",
                    help="vision: run YOLO object tracking on every Nth frame (default 3; "
                         "1 = every frame, slower). Tracks are kept between runs.")
    ap.add_argument("--time", default=None, metavar="HH:MM",
                    help="game: pretend it is this time of day (day/night demo)")
    ap.add_argument("--no-bluetooth", action="store_true", help="do not start bluetooth_id.py")
    ap.add_argument("--enable-object", action="store_true", help="vision: object power-up")
    ap.add_argument("--keys", action="store_true", help="game: keyboard fakes as well")
    ap.add_argument("--verbose", action="store_true", help="show start-up noise too")
    ap.add_argument("--no-gaze", action="store_true", help="vision: no webcam gaze tracking")
    ap.add_argument("--gaze-adaptation", choices=("on", "off"), default="on",
                    help="game: gaze-adaptive HUD on (default) or off (baseline)")
    ap.add_argument("--participant", default=None, help="game: participant id for gaze logs")
    ap.add_argument("--ar-lan", action="store_true",
                    help="hub: let the Unity AR viewer on ANOTHER laptop (same network) connect; "
                         "it only receives the live run, nothing from the camera")
    ap.add_argument("--experiment", default=None, metavar="ID",
                    help="run the hands-vs-object experiment for participant ID instead of the game "
                         "(results: experiment_data/, analyse with anova.py)")
    args = ap.parse_args()

    os.system("")                  # turns on ANSI colours in old Windows consoles
    os.makedirs(LOG_DIR, exist_ok=True)

    if port_in_use():
        say("ayatla", f"WARNING: something already listens on {HOST}:{PORT} "
                      "(an old hub.py?). Close it, otherwise two hubs fight over the port.")
    if args.camera is not None:
        camera = args.camera
    elif args.no_camera_picker:
        camera = saved_camera()
    else:
        camera = pick_camera()
        if camera is None:
            say("ayatla", "camera selection cancelled - AYATLA was not started.")
            return
    say("ayatla", f"using Camera {camera + 1} (index {camera}); change it any time in Settings")

    # A start value, not a lock: Settings can still switch the camera later.
    hub_args = ["--camera", str(camera)]
    if args.ar_lan:
        hub_args.append("--lan")
    vision_args = ["--start-camera", str(camera), "--yolo-every", str(max(1, args.yolo_every))]
    if args.lean_view:
        vision_args.append("--lean-view")
    if args.enable_object:
        vision_args.append("--enable-object")
    if args.no_gaze:
        vision_args.append("--no-gaze")
    game_args = ["--keys"] if args.keys else []
    game_args += ["--gaze-adaptation", args.gaze_adaptation]
    if args.participant:
        game_args += ["--participant", args.participant]
    if args.time:
        game_args += ["--time", args.time]

    hub = Managed("hub", "hub.py", hub_args, ready_text="Listening on", verbose=args.verbose)
    clients = [Managed("vision", "vision.py", vision_args, verbose=args.verbose)]
    clients.append(Managed("action", "action_recognizer.py", ["--mode", "hub"], verbose=args.verbose))
    if args.experiment:
        # Experiment mode: same vision + $1 services, but the experiment window replaces the game
        # (no Bluetooth needed). It ends when the experiment window is closed.
        game = Managed("exper", "experiment.py", ["--participant", args.experiment], verbose=args.verbose)
    else:
        if not args.no_bluetooth:
            clients.append(Managed("bt", "bluetooth_id.py", verbose=args.verbose))
        game = Managed("game", "game.py", game_args, verbose=args.verbose)
    clients.append(game)
    everyone = [hub] + clients

    say("ayatla", "starting AYATLA...  (Ctrl+C here stops everything)")
    if PYTHON != VENV_PYTHON:
        say("ayatla", "WARNING: no .venv found - using this Python. If vision fails, create it: "
                      "python -m venv .venv  then  .venv\\Scripts\\python -m pip install -r requirements.txt")
    hub.start()
    if not hub.ready.wait(HUB_READY_TIMEOUT):
        say("ayatla", "hub did not report ready in time; starting the others anyway "
                      "(they retry every 2 s)")
    for c in clients:
        c.start()

    reason = "stopped"
    try:
        while True:
            time.sleep(0.5)
            for m in everyone:
                if m.running() or m.gave_up or m.proc is None:
                    continue
                code = m.exit_code()
                if m is game and code == 0:
                    reason = "the game was closed"
                    raise StopIteration
                if m.note_crash():
                    say("ayatla", f"{m.tag} exited (code {code}); restarting in {RESTART_DELAY:.0f} s...")
                    time.sleep(RESTART_DELAY)
                    m.start()
                else:
                    m.gave_up = True
                    say("ayatla", f"{m.tag} keeps crashing - giving up. See logs/{m.tag}.log")
                    if m is game or m is hub:
                        reason = f"{m.tag} cannot run"
                        raise StopIteration
    except StopIteration:
        pass
    except KeyboardInterrupt:
        reason = "Ctrl+C"

    say("ayatla", f"shutting down ({reason})...")
    for m in reversed(everyone):      # clients first, hub last
        m.stop()
    say("ayatla", "all processes stopped. Logs are in logs/.")


if __name__ == "__main__":
    main()

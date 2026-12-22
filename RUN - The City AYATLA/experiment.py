"""
experiment.py - within-subject timed-trial experiment: HANDS vs OBJECT.

Question: is it faster / more reliable to give a command with a HAND SIGN
(MediaPipe Hands) or by MOVING A REAL OBJECT ($1 on YOLO + ByteTrack tracks)?

Every participant does BOTH conditions (order counterbalanced by participant
number), 4 targets x 3 repeats = 12 timed trials per condition, after 2
untimed-for-analysis practice trials. The screen shows one prompt at a time;
the trial ends when the matching command arrives from the real system, or
after 10 s (counted as a failure).

    hands   : show 1 / 2 / 3 fingers, or an open palm     (vision.py gesture)
    object  : swipe an object LEFT / RIGHT / UP, or draw a CIRCLE with it
                                                          (action_recognizer.py action)

It uses no camera of its own: vision.py owns the webcam, this program only
listens to the hub. Start everything with

    python run_ayatla.py --experiment P01

Output (appended; one file for all participants), in experiment_data/:
    trials.csv    one row per trial
    ratings.csv   ease / effort rating (1-7) after each condition
Analyse with:  python anova.py

Keys: SPACE starts a block, 1-7 answers the rating questions, ESC aborts.
"""
import argparse
import csv
import json
import os
import queue
import random
import re
import socket
import threading
import time

from common import HOST, PORT

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "experiment_data")

HAND_SIGNS = ("open_palm", "thumbs_up", "ok_sign", "fingers_1", "fingers_2", "fingers_3", "fingers_4")
TARGETS = {
    "hands": ("fingers_1", "fingers_2", "fingers_3", "open_palm"),
    "object": ("swipe_left", "swipe_right", "swipe_up", "circle"),
}
PROMPTS = {
    "fingers_1": "Show ONE finger",
    "fingers_2": "Show TWO fingers",
    "fingers_3": "Show THREE fingers",
    "open_palm": "Show an OPEN PALM",
    "swipe_left": "Swipe your object to the LEFT",
    "swipe_right": "Swipe your object to the RIGHT",
    "swipe_up": "Swipe your object UP",
    "circle": "Draw a CIRCLE with your object",
}
INTRO = {
    "hands": ["HANDS", "Answer each prompt with a hand sign.", "Hold the hand in front of the camera."],
    "object": ["OBJECT", "Hold a real object (bottle, cup, phone) and move it as prompted.",
               "Pause briefly after each move so it is recognised."],
}
REPEATS = 3                # per target in the timed block  -> 12 trials per condition
PRACTICE_TRIALS = 2
TRIAL_TIMEOUT = 10.0       # s: no match -> failure
READY_SECONDS = 1.4        # blank "get ready" before each prompt
FEEDBACK_SECONDS = 0.7
CONDITIONS = ("hands", "object")

TRIAL_FIELDS = ["participant", "order", "condition", "phase", "trial", "target", "success",
                "time_s", "wrong", "timestamp"]
RATING_FIELDS = ["participant", "order", "condition", "ease_1to7", "effort_1to7", "timestamp"]


# ---------------------------------------------------------------- logic (no window needed)
def condition_order(participant, override=None):
    """Counterbalancing: odd participant numbers start with hands, even with object."""
    if override in ("hands_first", "object_first"):
        return CONDITIONS if override == "hands_first" else CONDITIONS[::-1]
    digits = re.findall(r"\d+", participant or "")
    n = int(digits[-1]) if digits else sum(map(ord, participant or ""))
    return CONDITIONS if n % 2 == 1 else CONDITIONS[::-1]


def make_sequence(targets, per_target, rng):
    """Shuffled targets, each `per_target` times, never the same one twice in a row."""
    for _ in range(2000):
        seq = list(targets) * per_target
        rng.shuffle(seq)
        if all(a != b for a, b in zip(seq, seq[1:])):
            return seq
    raise RuntimeError("could not build a trial sequence")


def response_label(condition, message):
    """What the system 'heard' in this condition (a target-style label), or None."""
    kind = message.get("type")
    if condition == "hands" and kind == "gesture":
        name = message.get("name") or message.get("gesture")
        return name if name in HAND_SIGNS else None
    if condition == "object" and kind == "action":
        if message.get("source") != "object" or not message.get("accepted", True):
            return None
        name = str(message.get("name") or "")
        if name.startswith("obj_circle"):
            return "circle"
        return name[4:] if name.startswith("obj_") else None
    return None


class Trial:
    """One prompt: first matching response = success; other responses count as wrong."""

    def __init__(self, condition, target, now):
        self.condition, self.target, self.started = condition, target, now
        self.wrong = 0
        self.done = False
        self.success = False
        self.time_s = None

    def feed(self, message, now):
        if self.done:
            return None
        label = response_label(self.condition, message)
        if label is None:
            return None
        if label == self.target:
            self.done, self.success, self.time_s = True, True, round(now - self.started, 3)
            return "success"
        self.wrong += 1
        return "wrong"

    def check_timeout(self, now):
        if not self.done and now - self.started >= TRIAL_TIMEOUT:
            self.done, self.success, self.time_s = True, False, TRIAL_TIMEOUT
            return True
        return False


def append_rows(path, fields, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------- hub connection
class HubLink(threading.Thread):
    """Listens to the hub (role 'experiment'); received messages go into `inbox`."""

    def __init__(self, host, port):
        super().__init__(daemon=True)
        self.host, self.port = host, port
        self.inbox = queue.Queue()
        self.sock = None
        self.connected = False
        self._halt = threading.Event()

    def run(self):
        while not self._halt.is_set():
            try:
                s = socket.create_connection((self.host, self.port), timeout=3)
                s.settimeout(None)
                self.sock, self.connected = s, True
                self.send({"type": "hello", "role": "experiment"})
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
                self.connected, self.sock = False, None
            self._halt.wait(2.0)

    def send(self, message):
        try:
            if self.sock:
                self.sock.sendall((json.dumps(message) + "\n").encode("utf-8"))
        except OSError:
            pass

    def stop(self):
        self._halt.set()


# ---------------------------------------------------------------- window
def run(args):
    import pygame

    participant = args.participant
    order = condition_order(participant, args.order)
    rng = random.Random(args.seed if args.seed is not None else f"{participant}")
    order_label = "-".join(order)
    trials_csv = os.path.join(DATA_DIR, "trials.csv")
    ratings_csv = os.path.join(DATA_DIR, "ratings.csv")

    link = HubLink(args.host, args.port)
    link.start()

    pygame.init()
    screen = pygame.display.set_mode((1000, 640))
    pygame.display.set_caption(f"AYATLA experiment - {participant}")
    big, mid, small = (pygame.font.SysFont("segoeui", s) for s in (64, 34, 22))
    clock = pygame.time.Clock()

    # block plan: practice + timed + two ratings, per condition
    plan = []
    for cond in order:
        plan.append(("block", cond, True, make_sequence(TARGETS[cond], 1, rng)[:PRACTICE_TRIALS]))
        plan.append(("block", cond, False, make_sequence(TARGETS[cond], REPEATS, rng)))
        plan.append(("rating", cond, None, None))

    step = -1
    phase = "intro"
    seq, idx, trial, cond, practice = [], 0, None, None, False
    mark = time.time()
    feedback = ""
    rating_ease = None
    last_seen = "-"

    def next_step():
        nonlocal step, phase, seq, idx, cond, practice, trial, rating_ease
        step += 1
        if step >= len(plan):
            phase = "done"
            return
        kind, cond, practice, seq = plan[step]
        idx, trial, rating_ease = 0, None, None
        phase = "intro" if kind == "block" else "rate_ease"

    def finish_trial():
        row = {"participant": participant, "order": order_label, "condition": cond,
               "phase": "practice" if practice else "test", "trial": idx + 1, "target": trial.target,
               "success": int(trial.success), "time_s": trial.time_s, "wrong": trial.wrong,
               "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
        append_rows(trials_csv, TRIAL_FIELDS, [row])

    next_step()
    running = True
    while running:
        now = time.time()
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                running = False
            elif event.type == pygame.KEYDOWN:
                if phase == "intro" and event.key in (pygame.K_SPACE, pygame.K_RETURN):
                    phase, mark = "ready", now
                elif phase in ("rate_ease", "rate_effort") and pygame.K_1 <= event.key <= pygame.K_7:
                    value = event.key - pygame.K_0
                    if phase == "rate_ease":
                        rating_ease, phase = value, "rate_effort"
                    else:
                        append_rows(ratings_csv, RATING_FIELDS, [{
                            "participant": participant, "order": order_label, "condition": cond,
                            "ease_1to7": rating_ease, "effort_1to7": value,
                            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}])
                        next_step()
                        mark = now
                elif phase == "done" and event.key in (pygame.K_SPACE, pygame.K_RETURN):
                    running = False

        # messages from the real system
        while True:
            try:
                m = link.inbox.get_nowait()
            except queue.Empty:
                break
            if m.get("type") == "state" and m.get("context") == "CALIBRATION":
                link.send({"type": "context", "value": "MAIN_MENU"})   # vision sends gestures from here on
            label = response_label(cond, m) if cond else None
            if label:
                last_seen = label
            if phase == "prompt" and trial is not None:
                result = trial.feed(m, now)
                if result == "success":
                    finish_trial()
                    feedback, phase, mark = "OK", "feedback", now

        if phase == "ready" and now - mark >= READY_SECONDS:
            trial = Trial(cond, seq[idx], now)
            phase, mark = "prompt", now
        elif phase == "prompt" and trial.check_timeout(now):
            finish_trial()
            feedback, phase, mark = "Missed", "feedback", now
        elif phase == "feedback" and now - mark >= FEEDBACK_SECONDS:
            idx += 1
            if idx >= len(seq):
                next_step()
                mark = now
            else:
                phase, mark = "ready", now

        # ---- draw
        screen.fill((16, 18, 28))

        def text(font, s, y, color=(235, 235, 245)):
            img = font.render(s, True, color)
            screen.blit(img, ((1000 - img.get_width()) // 2, y))

        if phase == "intro":
            lines = INTRO[cond]
            text(big, lines[0], 120, (140, 200, 255))
            text(mid, lines[1], 240)
            text(mid, lines[2], 290)
            text(mid, ("Practice: 2 trials (not analysed)" if practice else f"{len(seq)} timed trials"), 380,
                 (255, 200, 120))
            text(small, "Press SPACE when the participant is ready", 520, (170, 175, 195))
        elif phase == "ready":
            text(mid, f"{idx + 1} / {len(seq)}", 250, (170, 175, 195))
            text(big, "Get ready...", 300, (170, 175, 195))
        elif phase == "prompt":
            text(small, f"{idx + 1} / {len(seq)}", 110, (170, 175, 195))
            text(big, PROMPTS[trial.target], 260)
            remaining = max(0.0, TRIAL_TIMEOUT - (now - trial.started))
            pygame.draw.rect(screen, (60, 64, 90), (200, 400, 600, 14), border_radius=7)
            pygame.draw.rect(screen, (140, 200, 255), (200, 400, int(600 * remaining / TRIAL_TIMEOUT), 14),
                             border_radius=7)
        elif phase == "feedback":
            text(big, feedback, 280, (120, 230, 150) if feedback == "OK" else (255, 140, 140))
        elif phase in ("rate_ease", "rate_effort"):
            q = ("How EASY was it to give commands with " if phase == "rate_ease"
                 else "How TIRING was it to give commands with ")
            text(mid, q + cond.upper() + "?", 200)
            text(mid, "1 = " + ("very hard" if phase == "rate_ease" else "not tiring") + "      7 = "
                 + ("very easy" if phase == "rate_ease" else "very tiring"), 270, (170, 175, 195))
            text(mid, "Press a number key 1 - 7", 380, (255, 200, 120))
        elif phase == "done":
            text(big, "Thank you!", 240, (120, 230, 150))
            text(mid, "The experiment is finished.", 340)
            text(small, "Press SPACE to close", 520, (170, 175, 195))

        status = ("hub: connected" if link.connected else "hub: NOT connected") + f"   heard: {last_seen}"
        img = small.render(status, True, (110, 115, 140))
        screen.blit(img, (14, 610))
        pygame.display.flip()
        clock.tick(60)

    link.stop()
    pygame.quit()


def main():
    ap = argparse.ArgumentParser(description="AYATLA hands-vs-object experiment")
    ap.add_argument("--participant", required=True, help="participant id, e.g. P01")
    ap.add_argument("--order", choices=("hands_first", "object_first"), default=None,
                    help="override the counterbalanced order (default: odd number = hands first)")
    ap.add_argument("--seed", default=None)
    ap.add_argument("--host", default=HOST)
    ap.add_argument("--port", type=int, default=PORT)
    run(ap.parse_args())


if __name__ == "__main__":
    main()

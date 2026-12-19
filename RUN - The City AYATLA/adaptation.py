"""
adaptation.py - gaze-adaptive interface for AYATLA + the arbiter that keeps
several adaptive systems (gaze: Abdo, facial expression: Tiko) from fighting
over the same part of the interface.

Pure Python (no pygame), so it can be unit-tested and reused.

1. AdaptationArbiter
   Every adaptive change goes through request(source, channel, value, ...).
     * Each channel has ONE owner. Gaze owns the HUD visibility and the
       attention cue; the emotion system owns pace/difficulty, theme and
       encouragement. A request from a non-owner is rejected (and logged).
     * Shared channels (the message banner) use priorities:
       SAFETY (3) > ADAPTIVE (2) > INFO (1). A lower priority never replaces
       a higher one before its hold time ends.
     * Stability: a channel changes value at most once per min_interval
       (hysteresis), except for SAFETY requests.
     * While a SAFETY item is active (gaze attention cue), changes to the
       gameplay channels (pace, difficulty, theme) are DEFERRED and applied
       once it ends, so two adaptations never change the screen at once.

2. GazeAdaptation
   Turns the gaze stream into two observable interface changes in PLAYING:
     a) Glanceable HUD: while the player watches the road, the HUD panels fade
        to HUD_DIM_ALPHA (less clutter); when they look up at the HUD it
        returns to full opacity and the panel nearest the gaze is highlighted.
     b) Attention cue: if the player looks away from the road while an
        obstacle in their lane is about to arrive, a pulsing cue marks the
        obstacle's lane and an "EYES ON ROAD" badge appears AT the gaze point.
   Low-confidence gaze -> no adaptation (the original interface is shown).
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

INFO, ADAPTIVE, SAFETY = 1, 2, 3

# channel -> owner (None = shared, decided by priority)
CHANNEL_OWNERS = {
    "hud_visibility": "gaze",     # HUD opacity / highlighted panel
    "attention_cue": "gaze",      # eyes-on-road cue (safety)
    "game_pace": "emotion",       # speed multiplier (Tiko)
    "difficulty": "emotion",      # spawn gaps etc. (Tiko)
    "theme": "emotion",           # colour scheme / mood (Tiko)
    "encouragement": "emotion",   # emotion messages (Tiko)
    "banner": None,               # shared message banner
}
# Gameplay channels are frozen while a SAFETY item is active.
FREEZE_DURING_SAFETY = ("game_pace", "difficulty", "theme")
MIN_INTERVAL = {                  # seconds between two value changes
    "hud_visibility": 0.25, "attention_cue": 0.0, "game_pace": 3.0,
    "difficulty": 5.0, "theme": 5.0, "encouragement": 4.0, "banner": 1.0,
}


class AdaptationArbiter:
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.values: Dict[str, dict] = {}      # channel -> {value, source, priority, until, since}
        self.deferred: Dict[str, dict] = {}
        self.log: List[tuple] = []             # (time, source, channel, value, decision)

    def _note(self, now, source, channel, value, decision):
        self.log.append((round(now, 3), source, channel, value, decision))
        if len(self.log) > 5000:
            del self.log[:1000]

    def safety_active(self, now=None) -> bool:
        now = self.clock() if now is None else now
        return any(v["priority"] >= SAFETY and (v["until"] is None or v["until"] > now)
                   and v["value"] not in (None, False) for v in self.values.values())

    def request(self, source: str, channel: str, value, priority: int = ADAPTIVE,
                hold: float = 0.0, now: Optional[float] = None) -> bool:
        """Ask to set channel=value. Returns True if applied now.
        hold: seconds the value is protected from lower-priority requests
        (shared channels) / kept before it expires (None = until replaced)."""
        now = self.clock() if now is None else now
        owner = CHANNEL_OWNERS.get(channel, "unknown")
        if owner == "unknown":
            self._note(now, source, channel, value, "rejected: unknown channel")
            return False
        if owner is not None and owner != source:
            self._note(now, source, channel, value, f"rejected: owned by {owner}")
            return False
        cur = self.values.get(channel)
        if cur and cur["value"] == value and cur["source"] == source:
            if hold:
                cur["until"] = now + hold
            return True                                   # no change
        if channel in FREEZE_DURING_SAFETY and priority < SAFETY and self.safety_active(now):
            self.deferred[channel] = {"source": source, "value": value, "priority": priority, "hold": hold}
            self._note(now, source, channel, value, "deferred: safety cue active")
            return False
        if cur and (cur["until"] is None or cur["until"] > now):
            if owner is None and priority < cur["priority"]:
                self._note(now, source, channel, value, "rejected: higher priority active")
                return False
            if priority < SAFETY and now - cur["since"] < MIN_INTERVAL.get(channel, 0.0):
                self._note(now, source, channel, value, "rejected: too soon (stability)")
                return False
        self.values[channel] = {"value": value, "source": source, "priority": priority,
                                "until": (now + hold) if hold else None, "since": now}
        self._note(now, source, channel, value, "applied")
        return True

    def clear(self, source: str, channel: str, now: Optional[float] = None):
        now = self.clock() if now is None else now
        cur = self.values.get(channel)
        if cur and cur["source"] == source:
            del self.values[channel]
            self._note(now, source, channel, None, "cleared")

    def get(self, channel: str, default=None, now: Optional[float] = None):
        now = self.clock() if now is None else now
        cur = self.values.get(channel)
        if cur is None:
            return default
        if cur["until"] is not None and cur["until"] <= now:
            del self.values[channel]
            return default
        return cur["value"]

    def tick(self, now: Optional[float] = None):
        """Expire old values; apply deferred gameplay changes after safety ends."""
        now = self.clock() if now is None else now
        for ch in list(self.values):
            self.get(ch, now=now)
        if self.deferred and not self.safety_active(now):
            for ch, d in list(self.deferred.items()):
                del self.deferred[ch]
                self.values.pop(ch, None)     # deferred value is the newest wish
                self.request(d["source"], ch, d["value"], d["priority"], d["hold"], now)


# ---------------------------------------------------------------------------
# Gaze -> interface adaptation
# ---------------------------------------------------------------------------
LW, LH = 1920, 1080              # game canvas
HUD_DIM_ALPHA = 0.45             # HUD opacity while the player watches the road
ROAD_DWELL_TO_DIM = 1.0          # s of looking at the road before the HUD fades
HUD_DWELL_TO_FOCUS = 0.25        # s of looking at the HUD before it brightens
HUD_FOCUS_HOLD = 1.2             # s the HUD stays bright after the gaze leaves
OFFROAD_DWELL = 0.35             # s away from the road before a cue may fire
HAZARD_TTI = 1.4                 # s: obstacle "about to arrive" in the player's lane
CUE_RETURN_DWELL = 0.2           # s back on the road that ends the cue
CUE_COOLDOWN = 2.0               # s between two cues
MIN_GAZE_CONF = 0.35             # below this the gaze is ignored (fail-safe)
ALPHA_RATE = 3.0                 # opacity change per second (smooth fades)

# Top strip that contains all four HUD panels; road = central area below it.
TOP_HUD_BOTTOM = 0.22            # fraction of the screen height
ROAD_RECT = (0.14, 0.22, 0.86, 1.0)   # x0, y0, x1, y1 (fractions)


def hud_rects(left_handed: bool = False) -> Dict[str, Tuple[int, int, int, int]]:
    """Same geometry as Game.draw_playing (x mirrored in left-handed mode)."""
    def X(x, w):
        return LW - x - w if left_handed else x
    return {
        "score": (X(60, 300), 50, 300, 126),
        "distance": (X(380, 300), 50, 300, 126),
        "coins": (X(700, 260), 50, 260, 126),
        "powerup": (X(1460, 400), 50, 400, 126),
        "live": (X(1500, 360), 652, 360, 360),     # live tracking box with the camera view
    }


def classify_zone(x: float, y: float, left_handed: bool = False) -> str:
    """Coarse area of interest for a normalised gaze point: off_screen,
    hud_top, live_panel, road or periphery. Deliberately coarse: webcam gaze
    error is typically a large fraction of the screen."""
    if not (-0.02 <= x <= 1.02 and -0.02 <= y <= 1.02):
        return "off_screen"
    if y < TOP_HUD_BOTTOM:
        return "hud_top"
    lx, ly, lw, lh = hud_rects(left_handed)["live"]
    if lx / LW <= x <= (lx + lw) / LW and ly / LH <= y:
        return "live_panel"
    x0, y0, x1, y1 = ROAD_RECT
    if x0 <= x <= x1 and y0 <= y <= y1:
        return "road"
    return "periphery"


def nearest_hud(x: float, y: float, left_handed: bool = False) -> str:
    best, best_d = None, None
    for name, (rx, ry, rw, rh) in hud_rects(left_handed).items():
        if name == "live":
            continue
        cx, cy = (rx + rw / 2) / LW, (ry + rh / 2) / LH
        d = ((x - cx) * 16 / 9) ** 2 + (y - cy) ** 2
        if best_d is None or d < best_d:
            best, best_d = name, d
    return best


class GazeAdaptation:
    """Call update() every game frame while PLAYING; read hud_alpha,
    focus_panel and cue for drawing. Every cue is logged in events."""

    def __init__(self, arbiter: AdaptationArbiter, enabled: bool = True):
        self.arb = arbiter
        self.enabled = enabled
        self.reset()

    def reset(self):
        self.zone = "unknown"
        self.zone_since = 0.0
        self.road_since: Optional[float] = None
        self.hud_alpha = 1.0
        self.focus_panel: Optional[str] = None
        self.hud_bright_until = 0.0
        self.cue: Optional[dict] = None
        self.last_cue_end = -1e9
        self.events: List[dict] = []          # cue log for the experiment summary
        self.pending_would = None             # baseline condition: counterfactual cue

    def _set_zone(self, zone, now):
        if zone != self.zone:
            self.zone, self.zone_since = zone, now

    def update(self, now: float, gaze: Optional[dict], run=None, left_handed=False,
               allowed: bool = True, dt: float = 1 / 60):
        """gaze: {"x","y","conf","valid"} or None. run: game Run (or None).
        allowed=False (bad calibration) behaves like enabled=False."""
        ok = (gaze is not None and gaze.get("valid") and gaze.get("conf", 0) >= MIN_GAZE_CONF)
        if ok:
            zone = classify_zone(gaze["x"], gaze["y"], left_handed)
        else:
            zone = "unknown"
        self._set_zone(zone, now)
        dwell = now - self.zone_since
        active = self.enabled and allowed

        # ---- a) glanceable HUD ------------------------------------------
        target = 1.0
        if active and zone == "hud_top" and dwell >= HUD_DWELL_TO_FOCUS:
            self.hud_bright_until = now + HUD_FOCUS_HOLD
            self.focus_panel = nearest_hud(gaze["x"], gaze["y"], left_handed)
        if active and zone == "road" and dwell >= ROAD_DWELL_TO_DIM and now >= self.hud_bright_until:
            target = HUD_DIM_ALPHA
        if not active or now >= self.hud_bright_until:
            self.focus_panel = None
        step = ALPHA_RATE * dt
        self.hud_alpha += max(-step, min(step, target - self.hud_alpha))
        if active:
            self.arb.request("gaze", "hud_visibility",
                             {"alpha": round(self.hud_alpha, 2), "focus": self.focus_panel}, ADAPTIVE)

        # ---- b) attention cue -------------------------------------------
        hazard = self._hazard(run)
        off_road = zone in ("hud_top", "live_panel", "periphery", "off_screen") \
            and dwell >= OFFROAD_DWELL
        if self.cue is None:
            if hazard and off_road and now - self.last_cue_end >= CUE_COOLDOWN:
                cue = {"start": now, "run_t": round(getattr(run, "t", 0.0), 2),
                       "lane": hazard["lane"], "tti": round(hazard["tti"], 2),
                       "zone": zone, "gaze": (gaze["x"], gaze["y"]), "obj": id(hazard["obj"]),
                       "shown": active}
                if active:
                    self.arb.request("gaze", "attention_cue", True, SAFETY, hold=HAZARD_TTI + 0.6, now=now)
                self.cue = cue
        else:
            c = self.cue
            if ok:
                c["gaze"] = (gaze["x"], gaze["y"])
            back = zone == "road" and dwell >= CUE_RETURN_DWELL
            gone = hazard is None or id(hazard["obj"]) != c["obj"]
            if back and "returned" not in c:
                c["returned"] = round(now - c["start"] - CUE_RETURN_DWELL, 3)
            if back or gone or now - c["start"] > HAZARD_TTI + 0.6:
                c["end"] = now
                c["outcome"] = "returned" if "returned" in c else ("passed" if gone else "timeout")
                self.events.append({k: v for k, v in c.items() if k != "obj"})
                self.cue = None
                self.last_cue_end = now
                self.arb.clear("gaze", "attention_cue", now)

    def finish(self, now: float, outcome: str = "run_end"):
        """Close a cue that is still open when the run ends (e.g. a crash)."""
        if self.cue is not None:
            c = self.cue
            c["end"], c["outcome"] = now, outcome
            self.events.append({k: v for k, v in c.items() if k != "obj"})
            self.cue = None
            self.last_cue_end = now
            self.arb.clear("gaze", "attention_cue", now)

    @staticmethod
    def _hazard(run):
        """Nearest obstacle in the player's lane that arrives within HAZARD_TTI."""
        if run is None or getattr(run, "over", False) or getattr(run, "grace", 0) > 0:
            return None
        speed = max(getattr(run, "speed", 0.0), 1e-3)
        best = None
        for o in getattr(run, "objs", []):
            if o.get("k") != "obstacle" or o.get("dead") or o["lane"] != run.lane:
                continue
            tti = o["z"] / speed
            if 0.05 < tti <= HAZARD_TTI and (best is None or tti < best["tti"]):
                best = {"lane": o["lane"], "tti": tti, "obj": o}
        return best

    @property
    def cue_visible(self) -> bool:
        return self.cue is not None and self.cue["shown"]

"""
time_of_day.py - day/night cycle that follows the laptop clock.

Pure functions (no pygame) used by game.py to colour the city:

    hour_of()                 local time as a float hour, e.g. 18.5 = 18:30
    phase(hour)               {"key": "evening", "label": "Evening", "greeting": "Good evening"}
    sky(hour, night_top, night_horizon)
                              sky colours, light level, sun / moon position, stars
    parse_clock("21:30")      -> 21.5   (for the --time demo option)

Phases (local time):
    Night      21:00 - 05:00
    Dawn       05:00 - 07:00
    Morning    07:00 - 12:00
    Afternoon  12:00 - 17:00
    Evening    17:00 - 21:00   (sunset ~18:30, dusk until ~20:00)

The night colours come from the player's theme, so each profile keeps its own
look after dark; daytime colours are shared.
"""

import math
import time

PHASES = (  # (start hour, key, label, greeting)
    (0.0, "night", "Night", "Good night"),
    (5.0, "dawn", "Dawn", "Good morning"),
    (7.0, "morning", "Morning", "Good morning"),
    (12.0, "afternoon", "Afternoon", "Good afternoon"),
    (17.0, "evening", "Evening", "Good evening"),
    (21.0, "night", "Night", "Good night"),
)

# Hours used by the in-game preview key (one per phase).
PREVIEW_HOURS = (6.0, 9.5, 14.5, 18.5, 23.0)

SUNRISE, SUNSET = 6.0, 19.5

# (hour, top colour, horizon colour, light 0..1); None = the theme's night colour.
_KEYS = (
    (0.0, None, None, 0.0),
    (4.75, None, None, 0.0),
    (6.0, (64, 66, 128), (246, 160, 122), 0.45),
    (8.0, (78, 138, 214), (186, 216, 242), 0.9),
    (12.0, (60, 126, 214), (168, 208, 246), 1.0),
    (16.0, (72, 128, 204), (210, 204, 196), 0.9),
    (18.25, (74, 66, 138), (252, 138, 88), 0.55),
    (19.75, (36, 32, 84), (118, 68, 120), 0.22),
    (21.0, None, None, 0.0),
    (24.0, None, None, 0.0),
)


def hour_of(now=None):
    t = time.localtime(now)
    return t.tm_hour + t.tm_min / 60.0 + t.tm_sec / 3600.0


def parse_clock(value):
    """'HH:MM' or 'HH' -> float hour. Raises ValueError for bad input."""
    parts = str(value).strip().split(":")
    if not 1 <= len(parts) <= 2:
        raise ValueError(f"expected HH:MM, got {value!r}")
    h = int(parts[0])
    m = int(parts[1]) if len(parts) == 2 else 0
    if not (0 <= h <= 23 and 0 <= m <= 59):
        raise ValueError(f"expected HH:MM, got {value!r}")
    return h + m / 60.0


def clock_text(hour):
    hour %= 24.0
    h = int(hour)
    m = int(round((hour - h) * 60)) % 60
    return f"{h:02d}:{m:02d}"


def phase(hour):
    hour %= 24.0
    key = label = greeting = None
    for start, k, lab, greet in PHASES:
        if hour >= start:
            key, label, greeting = k, lab, greet
    return {"key": key, "label": label, "greeting": greeting}


def _mix(a, b, t):
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


def _smooth(t):
    return t * t * (3 - 2 * t)


def sky(hour, night_top, night_horizon):
    """Colours and celestial positions for this hour.

    Returns {"top", "horizon", "light", "sun", "moon", "stars"} where sun/moon
    are (progress 0..1 left->right, elevation 0..1) or None, and stars is the
    star opacity 0..1."""
    hour %= 24.0
    for (h0, t0, z0, l0), (h1, t1, z1, l1) in zip(_KEYS, _KEYS[1:]):
        if h0 <= hour <= h1:
            f = _smooth((hour - h0) / (h1 - h0)) if h1 > h0 else 0.0
            top = _mix(t0 or night_top, t1 or night_top, f)
            horizon = _mix(z0 or night_horizon, z1 or night_horizon, f)
            light = l0 + (l1 - l0) * f
            break
    else:                                   # unreachable: _KEYS covers 0..24
        top, horizon, light = night_top, night_horizon, 0.0

    sun = moon = None
    if SUNRISE <= hour <= SUNSET:
        p = (hour - SUNRISE) / (SUNSET - SUNRISE)
        sun = (p, math.sin(math.pi * p))
    else:
        night_len = 24.0 - (SUNSET - SUNRISE)
        p = ((hour - SUNSET) % 24.0) / night_len
        moon = (p, math.sin(math.pi * p))
    stars = max(0.0, min(1.0, (0.35 - light) / 0.35))
    return {"top": top, "horizon": horizon, "light": light,
            "sun": sun, "moon": moon, "stars": stars}

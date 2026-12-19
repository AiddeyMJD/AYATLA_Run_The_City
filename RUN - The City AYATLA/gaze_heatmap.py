#!/usr/bin/env python3
"""
gaze_heatmap.py - gaze recording and heatmaps for AYATLA.

In the game (game.py uses GazeRecorder):
  * every gaze sample from vision is appended to one CSV per app session:
        logs/gaze/session_<time>_<participant>.csv
  * each run (PLAYING -> GAME_OVER) is a heatmap session; at the end of a run
        logs/gaze/<time>_<participant>_run<N>_heatmap.png   heatmap over the last game frame
        logs/gaze/<time>_<participant>_run<N>_summary.json  dwell per area, cues, quality
  * reset: a new run starts a new heatmap automatically; F4 resets it by hand.
  * on exit: one heatmap per menu screen that collected enough samples.

Offline (regenerate / combine participants for the report):
    python gaze_heatmap.py logs/gaze/session_*.csv --out heatmaps/
    python gaze_heatmap.py logs/gaze/session_*.csv --context PLAYING --merge --out all_players.png
    python gaze_heatmap.py ... --background logs/gaze/<...>_background.png

Heatmap: each valid sample is a point weighted by its confidence; points are
accumulated on a quarter-resolution grid (480 x 270 for the 1920 x 1080
canvas), smoothed with a Gaussian whose width follows the calibration error,
normalised to 0..1 and colour-mapped on top of the screen it was recorded on.
Samples from the mouse simulator are labelled SIMULATED and must not be
reported as eye-tracking data.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
GAZE_LOG_DIR = BASE_DIR / "logs" / "gaze"
CANVAS_W, CANVAS_H = 1920, 1080
GRID = 4                       # accumulate on a 1/4 resolution grid
MIN_CONF = 0.35                # samples below this do not enter the heatmap
MIN_SIGMA_PX = 40.0            # Gaussian width floor (canvas pixels)
MIN_SAMPLES_FOR_MENU_MAP = 60  # menu screens need this many samples on exit

CSV_FIELDS = ["t", "session", "participant", "condition", "source", "run", "context",
              "x", "y", "conf", "valid", "zone", "cue", "calib_quality", "calib_error"]

# Colour map anchors (dark blue -> cyan -> yellow -> red), perceptually ordered.
_CMAP = np.array([[0, 0, 0.35], [0, 0.45, 1], [0, 1, 1], [0.5, 1, 0.3],
                  [1, 1, 0], [1, 0.55, 0], [1, 0, 0]], dtype=float)


def colormap(v: np.ndarray) -> np.ndarray:
    """v in 0..1 -> RGB 0..255 (H x W x 3)."""
    v = np.clip(v, 0, 1) * (len(_CMAP) - 1)
    i = np.minimum(v.astype(int), len(_CMAP) - 2)
    f = (v - i)[..., None]
    return ((_CMAP[i] * (1 - f) + _CMAP[i + 1] * f) * 255).astype(np.uint8)


def _gauss_kernel(sigma: float) -> np.ndarray:
    r = max(1, int(round(3 * sigma)))
    x = np.arange(-r, r + 1, dtype=float)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def _blur(a: np.ndarray, sigma: float) -> np.ndarray:
    k = _gauss_kernel(sigma)
    a = np.apply_along_axis(lambda r: np.convolve(r, k, mode="same"), 1, a)
    return np.apply_along_axis(lambda c: np.convolve(c, k, mode="same"), 0, a)


def density(samples: List[dict], sigma_px: float = 60.0, w: int = CANVAS_W, h: int = CANVAS_H) -> np.ndarray:
    """Confidence-weighted, Gaussian-smoothed gaze density (grid size), 0..1."""
    gw, gh = w // GRID, h // GRID
    acc = np.zeros((gh, gw), dtype=float)
    for s in samples:
        if not s.get("valid") or float(s.get("conf", 0)) < MIN_CONF:
            continue
        gx, gy = int(float(s["x"]) * gw), int(float(s["y"]) * gh)
        if 0 <= gx < gw and 0 <= gy < gh:
            acc[gy, gx] += float(s["conf"])
    if acc.sum() == 0:
        return acc
    d = _blur(acc, max(MIN_SIGMA_PX, sigma_px) / GRID)
    return d / d.max()


def sigma_for(error_frac: Optional[float]) -> float:
    """Gaussian width from the calibration error (fraction of screen width):
    half the expected error, at least MIN_SIGMA_PX."""
    if error_frac is None:
        return 60.0
    return max(MIN_SIGMA_PX, 0.5 * float(error_frac) * CANVAS_W)


def zone_shares(samples: List[dict]) -> Dict[str, float]:
    usable = [s for s in samples if s.get("valid") and float(s.get("conf", 0)) >= MIN_CONF]
    c = Counter(s.get("zone", "?") for s in usable)
    n = sum(c.values())
    return {k: round(v / n, 4) for k, v in sorted(c.items())} if n else {}


def render(samples: List[dict], background=None, title: str = "", sigma_px: float = 60.0,
           simulated: bool = False):
    """Return a pygame Surface (CANVAS size) with the heatmap drawn over
    background (a pygame Surface, a path, or None for a dark canvas)."""
    import pygame
    if not pygame.font.get_init():
        pygame.font.init()
    if isinstance(background, (str, Path)):
        background = pygame.image.load(str(background))
    out = pygame.Surface((CANVAS_W, CANVAS_H))
    if background is not None:
        bg = background if background.get_size() == (CANVAS_W, CANVAS_H) else \
            pygame.transform.smoothscale(background, (CANVAS_W, CANVAS_H))
        out.blit(bg, (0, 0))
        dark = pygame.Surface((CANVAS_W, CANVAS_H), pygame.SRCALPHA)
        dark.fill((0, 0, 0, 110))                    # keep the screen readable but quiet
        out.blit(dark, (0, 0))
    else:
        out.fill((14, 14, 22))
    d = density(samples, sigma_px)
    if d.any():
        rgb = colormap(d)
        alpha = (np.clip(d * 1.4, 0, 1) * 200).astype(np.uint8)
        alpha[d < 0.04] = 0                          # do not tint areas nobody looked at
        layer = pygame.Surface((d.shape[1], d.shape[0]), pygame.SRCALPHA)
        pygame.surfarray.pixels3d(layer)[:] = rgb.transpose(1, 0, 2)
        pygame.surfarray.pixels_alpha(layer)[:] = alpha.T
        out.blit(pygame.transform.smoothscale(layer, (CANVAS_W, CANVAS_H)), (0, 0))
    # title band (top) + colour legend (bottom right)
    font = pygame.font.SysFont("dejavusans,arial", 24, bold=True)
    small = pygame.font.SysFont("dejavusans,arial", 20)
    band = pygame.Surface((CANVAS_W, 52), pygame.SRCALPHA)
    band.fill((0, 0, 0, 200))
    out.blit(band, (0, 0))
    label = ("SIMULATED (mouse) - not eye-tracking data | " if simulated else "") + title
    out.blit(font.render(label, True, (255, 120, 120) if simulated else (240, 240, 250)), (24, 12))
    box = pygame.Surface((470, 52), pygame.SRCALPHA)
    box.fill((0, 0, 0, 200))
    out.blit(box, (CANVAS_W - 470, CANVAS_H - 52))
    bar = pygame.Surface((220, 18))
    pygame.surfarray.pixels3d(bar)[:] = colormap(np.tile(np.linspace(0, 1, 220), (18, 1))).transpose(1, 0, 2)
    out.blit(small.render("attention: low", True, (220, 220, 230)), (CANVAS_W - 460, CANVAS_H - 38))
    out.blit(bar, (CANVAS_W - 300, CANVAS_H - 35))
    out.blit(small.render("high", True, (220, 220, 230)), (CANVAS_W - 68, CANVAS_H - 38))
    return out


def save_surface(surface, path: Path):
    import pygame
    path.parent.mkdir(parents=True, exist_ok=True)
    pygame.image.save(surface, str(path))


# ---------------------------------------------------------------------------
# Recorder used by game.py
# ---------------------------------------------------------------------------
class GazeRecorder:
    def __init__(self, participant: str = "anon", condition: str = "adaptive",
                 log_dir: Path = GAZE_LOG_DIR):
        self.participant = "".join(c for c in participant if c.isalnum() or c in "-_") or "anon"
        self.condition = condition
        self.dir = Path(log_dir)
        self.session = time.strftime("%Y%m%d_%H%M%S")
        self.run_no = 0
        self.run_samples: List[dict] = []         # current heatmap session (one run)
        self.context_samples: Dict[str, List[dict]] = defaultdict(list)
        self.calib_quality, self.calib_error = "none", None
        self._csv = None
        self._writer = None
        self.exported: List[Path] = []

    # ---- recording
    def _open(self):
        if self._writer is None:
            self.dir.mkdir(parents=True, exist_ok=True)
            path = self.dir / f"session_{self.session}_{self.participant}.csv"
            self._csv = open(path, "a", newline="", encoding="utf-8")
            self._writer = csv.DictWriter(self._csv, fieldnames=CSV_FIELDS)
            if self._csv.tell() == 0:
                self._writer.writeheader()

    def set_calibration(self, quality: str, error: Optional[float]):
        self.calib_quality, self.calib_error = quality or "none", error

    def add(self, t: float, context: str, gaze: dict, zone: str, cue: bool, source: str):
        row = {"t": round(t, 3), "session": self.session, "participant": self.participant,
               "condition": self.condition, "source": source, "run": self.run_no if context == "PLAYING" else "",
               "context": context, "x": round(gaze.get("x", -1), 4) if gaze.get("valid") else "",
               "y": round(gaze.get("y", -1), 4) if gaze.get("valid") else "",
               "conf": round(float(gaze.get("conf", 0)), 3), "valid": int(bool(gaze.get("valid"))),
               "zone": zone, "cue": int(bool(cue)), "calib_quality": self.calib_quality,
               "calib_error": "" if self.calib_error is None else round(self.calib_error, 4)}
        try:
            self._open()
            self._writer.writerow(row)
        except OSError:
            pass
        sample = {"x": gaze.get("x"), "y": gaze.get("y"), "conf": float(gaze.get("conf", 0)),
                  "valid": bool(gaze.get("valid")), "zone": zone, "source": source}
        if context == "PLAYING":
            self.run_samples.append(sample)
        else:
            self.context_samples[context].append(sample)

    def new_run(self):
        """Start a new heatmap session (called when a new run begins)."""
        self.run_no += 1
        self.run_samples = []

    def reset(self):
        """Manual reset (F4): clear the current heatmap without exporting it."""
        self.run_samples = []

    # ---- export
    def _stem(self, what: str) -> Path:
        return self.dir / f"{self.session}_{self.participant}_{what}"

    def export_run(self, background=None, extra: Optional[dict] = None) -> Optional[Path]:
        if not self.run_samples:
            return None
        sources = {s["source"] for s in self.run_samples}
        simulated = sources != {"webcam"}
        usable = sum(1 for s in self.run_samples if s["valid"] and s["conf"] >= MIN_CONF)
        title = (f"AYATLA gaze heatmap | {self.participant} | run {self.run_no} | {self.condition} | "
                 f"{usable}/{len(self.run_samples)} samples | calibration {self.calib_quality}"
                 + (f" (err {self.calib_error * 100:.0f}% width)" if self.calib_error is not None else ""))
        surf = render(self.run_samples, background, title, sigma_for(self.calib_error), simulated)
        png = self._stem(f"run{self.run_no}_heatmap.png")
        save_surface(surf, png)
        if background is not None:
            save_surface(background, self._stem(f"run{self.run_no}_background.png"))
        summary = {
            "session": self.session, "participant": self.participant, "condition": self.condition,
            "run": self.run_no, "sources": sorted(sources), "samples": len(self.run_samples),
            "usable_samples": usable,
            "usable_ratio": round(usable / len(self.run_samples), 4),
            "mean_conf": round(float(np.mean([s["conf"] for s in self.run_samples])), 4),
            "zone_shares": zone_shares(self.run_samples),
            "calibration": {"quality": self.calib_quality, "error_frac_width": self.calib_error},
            **(extra or {}),
        }
        self._stem(f"run{self.run_no}_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
        self.exported.append(png)
        return png

    def export_contexts(self, snapshots: Optional[dict] = None) -> List[Path]:
        out = []
        for ctx, samples in self.context_samples.items():
            if len(samples) < MIN_SAMPLES_FOR_MENU_MAP:
                continue
            simulated = {s["source"] for s in samples} != {"webcam"}
            title = f"AYATLA gaze heatmap | {self.participant} | screen {ctx} | {len(samples)} samples"
            surf = render(samples, (snapshots or {}).get(ctx), title, sigma_for(self.calib_error), simulated)
            png = self._stem(f"{ctx.lower()}_heatmap.png")
            save_surface(surf, png)
            out.append(png)
        self.exported += out
        return out

    def close(self):
        if self._csv:
            self._csv.close()
            self._csv = self._writer = None


# ---------------------------------------------------------------------------
# Offline CLI
# ---------------------------------------------------------------------------
def load_csv(paths: List[str]) -> List[dict]:
    rows = []
    for p in paths:
        with open(p, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                r["valid"] = r.get("valid") == "1" and r.get("x") not in ("", None)
                if r["valid"]:
                    r["x"], r["y"] = float(r["x"]), float(r["y"])
                r["conf"] = float(r.get("conf") or 0)
                rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser(description="Regenerate / combine AYATLA gaze heatmaps from CSV logs")
    ap.add_argument("csv", nargs="+", help="session_*.csv files (wildcards allowed)")
    ap.add_argument("--context", default=None, help="only this screen, e.g. PLAYING")
    ap.add_argument("--run", default=None, help="only this run number")
    ap.add_argument("--condition", default=None, help="only adaptive / baseline")
    ap.add_argument("--merge", action="store_true", help="one heatmap for all files together")
    ap.add_argument("--background", default=None, help="PNG to draw under the heatmap")
    ap.add_argument("--allow-simulated", action="store_true", help="include mouse-simulated samples")
    ap.add_argument("--out", default="heatmaps", help="output folder (or .png with --merge)")
    args = ap.parse_args()
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

    paths = sorted({p for pat in args.csv for p in glob.glob(pat)})
    rows = load_csv(paths)
    if not args.allow_simulated:
        rows = [r for r in rows if r.get("source") == "webcam"]
    if args.context:
        rows = [r for r in rows if r.get("context") == args.context]
    if args.run:
        rows = [r for r in rows if str(r.get("run")) == str(args.run)]
    if args.condition:
        rows = [r for r in rows if r.get("condition") == args.condition]
    if not rows:
        raise SystemExit("no matching samples (webcam only unless --allow-simulated)")
    errs = [float(r["calib_error"]) for r in rows if r.get("calib_error")]
    sigma = sigma_for(float(np.median(errs)) if errs else None)
    simulated = any(r.get("source") != "webcam" for r in rows)

    groups = {"merged": rows} if args.merge else defaultdict(list)
    if not args.merge:
        for r in rows:
            groups[f"{r['participant']}_{r['session']}_{r.get('context')}"].append(r)
    for name, g in groups.items():
        people = sorted({r["participant"] for r in g})
        title = (f"AYATLA gaze heatmap | {len(people)} participant(s) | "
                 f"{args.context or 'all screens'} | {sum(r['valid'] for r in g)} samples")
        surf = render(g, args.background, title, sigma, simulated)
        out = Path(args.out) if (args.merge and args.out.endswith(".png")) else Path(args.out) / f"{name}.png"
        save_surface(surf, out)
        shares = zone_shares(g)
        print(f"{out}: {len(g)} samples, zones {shares}")


if __name__ == "__main__":
    main()

"""Build the AYATLA paper presentation (16:9 PPTX) from docs/paper.

Every number on the slides comes from the paper or from the logs it cites.
    python build_presentation.py          (needs python-pptx and matplotlib)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent / "paper"
GAME = HERE.parent.parent / "RUN - The City AYATLA"
OUT = HERE / "AYATLA_Paper_Presentation.pptx"
HEATMAP = GAME / "logs" / "gaze" / "20261219_231612_anon_run1_heatmap.png"

NAVY = RGBColor(0x0E, 0x1A, 0x2B)
NAVY_2 = RGBColor(0x16, 0x27, 0x3F)
TEAL = RGBColor(0x2F, 0xB8, 0xAC)
TEAL_LIGHT = RGBColor(0xD9, 0xF3, 0xF0)
INK = RGBColor(0x1F, 0x29, 0x37)
MUTED = RGBColor(0x5B, 0x67, 0x78)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
RED = RGBColor(0xC0, 0x39, 0x2B)
RED_LIGHT = RGBColor(0xFD, 0xEC, 0xEA)
FONT = "Segoe UI"

W, H = Inches(13.333), Inches(7.5)


# --------------------------------------------------------------- helpers
def text(slide, x, y, w, h, lines, size=18, color=INK, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, spacing=6, bullets=False):
    """lines: str or list of str / (str, dict) with per-line overrides."""
    box = slide.shapes.add_textbox(x, y, w, h)
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    if isinstance(lines, str):
        lines = [lines]
    for i, line in enumerate(lines):
        opts = {}
        if isinstance(line, tuple):
            line, opts = line
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = opts.get("align", align)
        p.space_after = Pt(opts.get("spacing", spacing))
        r = p.add_run()
        r.text = (("\u2022  " if bullets and not opts.get("plain") else "") + line)
        f = r.font
        f.name = FONT
        f.size = Pt(opts.get("size", size))
        f.bold = opts.get("bold", bold)
        f.color.rgb = opts.get("color", color)
    return box


def rect(slide, x, y, w, h, fill, line=None, shape=MSO_SHAPE.RECTANGLE, radius=None):
    s = slide.shapes.add_shape(shape, x, y, w, h)
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(1.25)
    s.shadow.inherit = False
    if radius is not None and shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    return s


def box_label(slide, x, y, w, h, title, sub="", fill=TEAL_LIGHT, line=TEAL, title_size=13, sub_size=10.5,
              title_color=INK):
    s = rect(slide, x, y, w, h, fill, line, MSO_SHAPE.ROUNDED_RECTANGLE, 0.12)
    tf = s.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.06)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = title
    r.font.name, r.font.size, r.font.bold, r.font.color.rgb = FONT, Pt(title_size), True, title_color
    if sub:
        p2 = tf.add_paragraph()
        p2.alignment = PP_ALIGN.CENTER
        r2 = p2.add_run()
        r2.text = sub
        r2.font.name, r2.font.size, r2.font.color.rgb = FONT, Pt(sub_size), MUTED
    return s


def arrow(slide, x1, y1, x2, y2, color=MUTED, width=2.0):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, x1, y1, x2, y2)
    c.line.color.rgb = color
    c.line.width = Pt(width)
    ln = c.line._get_or_add_ln()
    tail = ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"})
    ln.append(tail)
    return c


def notes(slide, body):
    slide.notes_slide.notes_text_frame.text = body


def base(prs, title, section=""):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    rect(s, 0, 0, W, Inches(1.05), NAVY)
    rect(s, 0, Inches(1.05), W, Inches(0.06), TEAL)
    text(s, Inches(0.55), Inches(0.18), Inches(10.5), Inches(0.75), title, size=28, color=WHITE, bold=True,
         anchor=MSO_ANCHOR.MIDDLE)
    if section:
        text(s, Inches(10.2), Inches(0.18), Inches(2.6), Inches(0.75), section.upper(), size=11,
             color=TEAL, bold=True, align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)
    n = len(prs.slides)
    text(s, Inches(0.55), Inches(7.05), Inches(9), Inches(0.35),
         "AYATLA: A Multimodal, Context-Aware and Adaptive Hands-Free Gaming System", size=10, color=MUTED)
    text(s, Inches(12.0), Inches(7.05), Inches(0.8), Inches(0.35), str(n), size=10, color=MUTED,
         align=PP_ALIGN.RIGHT)
    return s


def picture(slide, path, x, y, w=None, h=None, caption=None):
    pic = slide.shapes.add_picture(str(path), x, y, w, h)
    pic.line.color.rgb = RGBColor(0xD0, 0xD7, 0xE0)
    pic.line.width = Pt(0.75)
    if caption:
        text(slide, x, y + pic.height + Inches(0.05), pic.width, Inches(0.4), caption, size=11, color=MUTED)
    return pic


def pending(slide, owner, items, y=Inches(1.55)):
    panel = rect(slide, Inches(0.55), y, Inches(12.2), Inches(5.2), RED_LIGHT, RED, MSO_SHAPE.ROUNDED_RECTANGLE, 0.04)
    panel.line.dash_style = 4
    text(slide, Inches(0.9), y + Inches(0.3), Inches(11.5), Inches(0.5),
         f"To be added by {owner} \u2014 measured data only", size=20, color=RED, bold=True)
    text(slide, Inches(0.9), y + Inches(1.0), Inches(11.5), Inches(4.0), items, size=17, color=INK, bullets=True,
         spacing=10)


def fps_chart(path):
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=200)
    labels = ["Before:\nsequential loop\n(during play)", "After:\nparallel threads\n(median, 18 windows)",
              "Debug view\nafter change"]
    values = [3.8, 11.6, 30]
    colors = ["#9AA5B1", "#2FB8AC", "#0E1A2B"]
    bars = ax.bar(labels, values, color=colors, width=0.58)
    ax.errorbar([1], [11.6], yerr=[[11.6 - 7.7], [20.0 - 11.6]], fmt="none", ecolor="#1F2937", capsize=6, lw=1.4)
    for b, v, t in zip(bars, values, ["\u2248 3.8", "11.6\n(7.7\u201320.0)", "25\u201330"]):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.0 if v != 11.6 else 20.6, t, ha="center", va="bottom",
                fontsize=10, color="#1F2937")
    ax.set_ylabel("frames per second", fontsize=10)
    ax.set_ylim(0, 36)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=9)
    fig.tight_layout()
    fig.savefig(path, transparent=False, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- slides
def build(out=OUT):
    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H

    # 1 Title
    s = prs.slides.add_slide(prs.slide_layouts[6])
    rect(s, 0, 0, W, H, NAVY)
    rect(s, Inches(0.7), Inches(2.05), Inches(0.12), Inches(2.1), TEAL)
    text(s, Inches(1.05), Inches(1.0), Inches(11), Inches(0.6), "CS484 HUMAN-COMPUTER INTERACTION \u00b7 MSA UNIVERSITY \u00b7 FALL 2026",
         size=13, color=TEAL, bold=True)
    text(s, Inches(1.05), Inches(1.95), Inches(11.4), Inches(2.3),
         [("AYATLA", {"size": 54, "bold": True, "color": WHITE, "spacing": 2}),
          ("A Multimodal, Context-Aware and Adaptive Hands-Free Gaming System",
           {"size": 26, "color": WHITE})])
    text(s, Inches(1.05), Inches(4.6), Inches(11.4), Inches(1.2),
         [("Anas Mohamed \u00b7 Lydia Wagdi \u00b7 Youssef Tarek \u00b7 Ahmed Walid \u00b7 Abdelrahman Mohamed \u00b7 Youssef Gamal",
           {"size": 16, "color": RGBColor(0xC9, 0xD3, 0xE0)}),
          ("Faculty of Computer Science, MSA University", {"size": 14, "color": RGBColor(0x8F, 0x9C, 0xAE)})])
    text(s, Inches(1.05), Inches(6.3), Inches(11), Inches(0.5), "\u201cRun The City\u201d \u2014 an endless runner played without touching the computer",
         size=14, color=TEAL)
    notes(s, "Introduce the team and the project: a hands-free endless runner that uses one webcam and an optional Bluetooth device.")

    # 2 Agenda
    s = base(prs, "Agenda")
    items = ["Introduction and research objectives", "Related work", "System architecture",
             "Methodology: body control and $1 actions, objects, face, expression, gaze, context, AR",
             "Evaluation: implementation checks and live measurements",
             "Key findings, limitations and conclusion"]
    for i, it in enumerate(items):
        y = Inches(1.5 + i * 0.75)
        box_label(s, Inches(0.8), y, Inches(0.6), Inches(0.55), str(i + 1), fill=TEAL, line=TEAL, title_size=16,
                  title_color=WHITE)
        text(s, Inches(1.65), y, Inches(10.5), Inches(0.55), it, size=19, anchor=MSO_ANCHOR.MIDDLE)

    # 3 Introduction
    s = base(prs, "Why hands-free play?", "Introduction")
    text(s, Inches(0.6), Inches(1.45), Inches(6.6), Inches(5.3), [
        "Games assume the player holds a keyboard, mouse or controller",
        "That excludes players with limited hand function and suits neither shared spaces nor exercise-oriented play",
        "Almost every laptop has a webcam that sees posture, hands, face, gaze and nearby objects",
        "But every signal is noisy, they compete for one camera and processor, and an interface that reacts to all of them can become confusing",
    ], size=18, bullets=True, spacing=14)
    rect(s, Inches(7.6), Inches(1.55), Inches(5.15), Inches(5.0), TEAL_LIGHT, None, MSO_SHAPE.ROUNDED_RECTANGLE, 0.05)
    text(s, Inches(7.9), Inches(1.8), Inches(4.6), Inches(4.6), [
        ("AYATLA \u2014 Run The City", {"size": 20, "bold": True, "spacing": 12}),
        ("Three-lane endless runner", {"size": 16}),
        ("Step sideways to change lanes", {"size": 16}),
        ("Jump and squat with the whole body", {"size": 16}),
        ("Navigate every menu with hand signs", {"size": 16}),
        ("No keyboard or mouse from launch to exit", {"size": 16, "bold": True}),
        ("Phase IV adds objects, $1 actions, face ID, expression, gaze, context-based content and AR",
         {"size": 13, "color": MUTED}),
    ], spacing=8)

    # 4 Objectives
    s = base(prs, "Research objectives", "Introduction")
    objs = [("Stay hands-free", "Keep the game fully playable hands-free while new perception modules join the same webcam pipeline"),
            ("Context awareness", "Recognise the player and the situation (screen, identity, tracking) and create, read, update and delete personal content"),
            ("Cautious adaptation", "Adapt the interface to estimated expression and gaze: explainable, reversible and free of conflicts"),
            ("Verify the system", "Automated tests and live measurements, with adaptive and baseline conditions ready for a user study")]
    for i, (t, d) in enumerate(objs):
        x = Inches(0.6 + (i % 2) * 6.15)
        y = Inches(1.5 + (i // 2) * 2.7)
        rect(s, x, y, Inches(5.95), Inches(2.45), WHITE, RGBColor(0xD0, 0xD7, 0xE0), MSO_SHAPE.ROUNDED_RECTANGLE, 0.06)
        box_label(s, x + Inches(0.3), y + Inches(0.3), Inches(0.6), Inches(0.6), str(i + 1), fill=TEAL, line=TEAL,
                  title_size=18, title_color=WHITE)
        text(s, x + Inches(1.1), y + Inches(0.28), Inches(4.6), Inches(0.6), t, size=20, bold=True)
        text(s, x + Inches(1.1), y + Inches(0.9), Inches(4.6), Inches(1.5), d, size=15, color=MUTED)

    # 5 Related work
    s = base(prs, "Related work", "Background")
    rows = [("Hands-free vision input", "MediaPipe, BlazePose, MediaPipe Hands", "Body and hands as control channels"),
            ("Gesture and action recognition", "$1 (Wobbrock et al.), $P (Vatavu et al.), user-defined gestures", "Few templates, no training, inspectable"),
            ("Object detection and tracking", "YOLO, YOLO26, DeepSORT, ByteTrack", "Real-time boxes with stable identities"),
            ("Face and expression", "YuNet, SFace, FER+, blendshapes; Barrett et al. on emotion", "Expression treated only as an estimate"),
            ("Gaze", "Hansen & Ji, Kar & Corcoran, Jacob (Midas touch), WebGazer", "Gaze as an implicit, not a command, channel"),
            ("Context and AR", "Dey (context), Azuma (AR survey)", "Content follows screen, identity and tracking")]
    y0 = Inches(1.4)
    widths = [Inches(3.1), Inches(5.3), Inches(3.8)]
    xs = [Inches(0.55), Inches(3.65), Inches(8.95)]
    for j, head in enumerate(["Area", "Key work", "What AYATLA takes from it"]):
        rect(s, xs[j], y0, widths[j], Inches(0.5), NAVY_2)
        text(s, xs[j] + Inches(0.1), y0, widths[j], Inches(0.5), head, size=14, color=WHITE, bold=True,
             anchor=MSO_ANCHOR.MIDDLE)
    for i, r in enumerate(rows):
        y = y0 + Inches(0.5 + i * 0.85)
        rect(s, Inches(0.55), y, Inches(12.2), Inches(0.85), TEAL_LIGHT if i % 2 == 0 else WHITE)
        for j, cell in enumerate(r):
            text(s, xs[j] + Inches(0.1), y, widths[j] - Inches(0.15), Inches(0.85), cell, size=13.5,
                 bold=(j == 0), anchor=MSO_ANCHOR.MIDDLE)

    # 6 Architecture
    s = base(prs, "System architecture", "System")
    vx, vy = Inches(0.6), Inches(1.45)
    rect(s, vx, vy, Inches(3.6), Inches(5.35), WHITE, NAVY, MSO_SHAPE.ROUNDED_RECTANGLE, 0.04)
    text(s, vx, vy + Inches(0.05), Inches(3.6), Inches(0.4), "vision.py \u2014 single camera owner", size=13, bold=True,
         align=PP_ALIGN.CENTER)
    mods = [("Webcam frame", "newest frame only"), ("Pose + Hands", "parallel; lanes, signs, $1"),
            ("YOLO26n + ByteTrack", "background, every 3rd frame"), ("Face module", "YuNet, SFace, FER+ (\u22485 Hz)"),
            ("Gaze module", "Face Mesh + iris, ridge mapping")]
    for i, (t, d) in enumerate(mods):
        box_label(s, vx + Inches(0.25), vy + Inches(0.55 + i * 0.95), Inches(3.1), Inches(0.8), t, d,
                  fill=RGBColor(0xEE, 0xF1, 0xF5) if i == 0 else TEAL_LIGHT,
                  line=MUTED if i == 0 else TEAL)
    hub = box_label(s, Inches(5.25), Inches(2.85), Inches(2.6), Inches(2.4), "Hub",
                    "TCP 127.0.0.1:5000\nJSON lines\n\nshared state: context, mode, player, calibration",
                    fill=RGBColor(0xFF, 0xF1, 0xDD), line=RGBColor(0xE0, 0x8E, 0x2B), title_size=18, sub_size=11)
    box_label(s, Inches(5.35), Inches(1.45), Inches(2.4), Inches(0.85), "bluetooth_id.py", "BLE device scan",
              fill=RGBColor(0xE6, 0xF6, 0xEA), line=RGBColor(0x3A, 0xA8, 0x5B))
    gx, gy = Inches(8.95), Inches(1.45)
    rect(s, gx, gy, Inches(3.8), Inches(3.75), WHITE, NAVY, MSO_SHAPE.ROUNDED_RECTANGLE, 0.05)
    text(s, gx, gy + Inches(0.05), Inches(3.8), Inches(0.4), "game.py (Pygame)", size=13, bold=True, align=PP_ALIGN.CENTER)
    for i, (t, d) in enumerate([("Context manager", "profiles, content, CRUD"), ("Adaptation arbiter", "one owner per channel"),
                                ("Screens and run", "HUD, camera view, day/night")]):
        box_label(s, gx + Inches(0.25), gy + Inches(0.55 + i * 1.05), Inches(3.3), Inches(0.9), t, d,
                  fill=RGBColor(0xF0, 0xEC, 0xFA), line=RGBColor(0x7C, 0x5C, 0xC4))
    box_label(s, Inches(8.95), Inches(5.6), Inches(3.8), Inches(1.0), "Unity AR (Vuforia)", "marker-based mirror of the run",
              fill=RGBColor(0xE0, 0xF4, 0xF4), line=RGBColor(0x1E, 0x8C, 0x8C))
    arrow(s, Inches(4.2), Inches(3.55), Inches(5.25), Inches(3.55))
    text(s, Inches(4.15), Inches(2.85), Inches(1.15), Inches(0.7), "gestures, objects, face, gaze", size=9.5,
         color=MUTED, align=PP_ALIGN.CENTER)
    arrow(s, Inches(5.25), Inches(4.55), Inches(4.2), Inches(4.55))
    text(s, Inches(4.15), Inches(4.6), Inches(1.15), Inches(0.6), "context, commands", size=9.5, color=MUTED,
         align=PP_ALIGN.CENTER)
    arrow(s, Inches(6.55), Inches(2.3), Inches(6.55), Inches(2.85))
    arrow(s, Inches(7.85), Inches(3.4), Inches(8.95), Inches(3.4))
    arrow(s, Inches(8.95), Inches(4.3), Inches(7.85), Inches(4.3))
    text(s, Inches(7.8), Inches(2.75), Inches(1.2), Inches(0.6), "state, events", size=9.5, color=MUTED, align=PP_ALIGN.CENTER)
    text(s, Inches(7.8), Inches(4.35), Inches(1.2), Inches(0.6), "context requests, run_state", size=9.5, color=MUTED,
         align=PP_ALIGN.CENTER)
    arrow(s, Inches(6.55), Inches(5.25), Inches(8.95), Inches(6.1))
    text(s, Inches(6.0), Inches(5.85), Inches(2.4), Inches(0.4), "run_state (10 Hz)", size=9.5, color=MUTED)
    notes(s, "Only vision opens the webcam; every module runs on its frames. The hub keeps the shared state and relays typed JSON "
             "messages. Each module is optional: if it is missing or disabled the game keeps running.")

    # 7 Body control + $1
    s = base(prs, "Body control and $1 action recognition", "Methodology")
    text(s, Inches(0.6), Inches(1.4), Inches(6.0), Inches(5.4), [
        ("Gameplay controls (every frame)", {"bold": True, "size": 19, "plain": True}),
        "Lane = the image third holding most body landmarks",
        "Squat: head below a line at 30% of the image height",
        "Jump: both wrists above that line, confirmed by $P templates",
        "Menus: hand signs (1\u20134 fingers, OK, open palm, thumbs up) and a held crossed-arms X",
    ], size=16, bullets=True, spacing=10)
    text(s, Inches(6.9), Inches(1.4), Inches(5.9), Inches(5.4), [
        ("$1 action recognizer (Phase IV)", {"bold": True, "size": 19, "plain": True}),
        "Skeleton: nose, shoulder midpoint, wrists in shoulder widths; 35 templates (jump, squat, lean left/right); threshold 0.75",
        "Objects: per-track centre paths; 8 templates (4 swipes, 2 circles, check, zigzag); threshold 0.72",
        "64 points, 250-unit square, search within \u00b115\u00b0 so left and right swipes stay distinct",
        "Publishes separate action events; it never triggers a second game command",
    ], size=16, bullets=True, spacing=10)

    # 8 Objects
    s = base(prs, "Object detection and tracking", "Methodology")
    text(s, Inches(0.6), Inches(1.4), Inches(7.2), Inches(5.4), [
        "YOLO26 nano through Ultralytics, ByteTrack for identities across frames",
        "Same camera frames as MediaPipe; no second webcam",
        "Input 480 px, confidence 0.35, desk-relevant COCO classes only: person, ball, bottle, cup, mouse, remote, keyboard, phone, book",
        "Background thread on every third frame, so gestures never wait for it",
        "Per track: ID, class, confidence, box, centre, ~32-point trajectory (pixels and normalised)",
        "A stable non-person object held high in the image grants the stored power-up",
    ], size=16, bullets=True, spacing=11)
    rect(s, Inches(8.2), Inches(1.55), Inches(4.55), Inches(4.9), RGBColor(0xF4, 0xF6, 0xF9), RGBColor(0xD0, 0xD7, 0xE0),
         MSO_SHAPE.ROUNDED_RECTANGLE, 0.04)
    text(s, Inches(8.45), Inches(1.75), Inches(4.1), Inches(4.6), [
        ("Hub message: objects", {"bold": True, "size": 15}),
        ("{ \"type\": \"objects\",", {"size": 12.5}),
        ("  \"objects\": [{", {"size": 12.5}),
        ("    \"track_id\": 7,", {"size": 12.5}),
        ("    \"class_name\": \"bottle\",", {"size": 12.5}),
        ("    \"confidence\": 0.91,", {"size": 12.5}),
        ("    \"cx_norm\": 0.42, \"cy_norm\": 0.31,", {"size": 12.5}),
        ("    \"trajectory_norm\": [...] }] }", {"size": 12.5}),
        ("Used by the $1 object recognizer and the AR view", {"size": 12.5, "color": MUTED}),
    ], spacing=2)

    # 9 Face ID
    s = base(prs, "Face identification", "Methodology")
    steps = [("Detect", "YuNet on a 0.75\u00d7 frame\nscore \u2265 0.9, width \u2265 40 px"),
             ("Enrol (with consent)", "15 samples \u2265 0.25 s apart\nsharp, \u2265 80 px, 25 s timeout"),
             ("Match", "SFace 128-D embedding\ncosine \u2265 0.40, lead \u2265 0.05"),
             ("Decide", "4 of last 6 frames agree\nunknown after 3 s")]
    for i, (t, d) in enumerate(steps):
        x = Inches(0.6 + i * 3.1)
        box_label(s, x, Inches(1.6), Inches(2.75), Inches(1.6), t, d, title_size=16, sub_size=12)
        if i < 3:
            arrow(s, x + Inches(2.75), Inches(2.4), x + Inches(3.1), Inches(2.4), color=TEAL)
    text(s, Inches(0.6), Inches(3.6), Inches(12.2), Inches(3.2), [
        "Bluetooth and face sign-in load the same player profile; guest mode stores nothing",
        "No decision within 4 s falls back to Bluetooth identification",
        "Privacy: only embeddings, a display name and the consent flag are stored locally; no images; command-line list and delete",
        "Not a security feature: there is no liveness check, so a photo could be shown to the camera",
    ], size=17, bullets=True, spacing=12)

    # 10 Expression
    s = base(prs, "Expression monitoring and adaptive pace", "Methodology")
    text(s, Inches(0.6), Inches(1.4), Inches(5.6), Inches(5.4), [
        "Three coarse estimates: positive, neutral, strained. They describe a facial configuration, not a feeling",
        "FER+ alone scored a deliberate frown as neutral, so blendshape tension (brow down, frown, lip press) is fused in",
        "Tension is compared with each player's own resting level",
        "Hysteresis: strained on > 0.6 for 4 s, off < 0.4 for 6 s",
        "Assist: speed \u00d70.85, row gap \u00d71.2, eased over 2 s, at most one switch per 10 s",
    ], size=15.5, bullets=True, spacing=10)
    picture(s, PAPER / "fig_assist.png", Inches(6.5), Inches(1.5), w=Inches(6.25),
            caption="Assist mode during a run (rendered with a simulated strained estimate)")

    # 11 Gaze pipeline
    s = base(prs, "Webcam gaze tracking", "Methodology")
    steps = [("Face region", "from the pose landmarks\n320\u00d7320 crop"),
             ("Eye and iris", "Face Mesh with iris\n478 landmarks"),
             ("Features", "iris offset h, v\n+ head yaw, pitch"),
             ("Confidence", "openness, eye size,\nagreement, pose"),
             ("Mapping", "2nd-order ridge\n\u03bb by cross-validation"),
             ("Smoothing", "One Euro filter\n15 Hz to the game")]
    for i, (t, d) in enumerate(steps):
        x = Inches(0.55 + i * 2.07)
        box_label(s, x, Inches(1.6), Inches(1.85), Inches(1.55), t, d, title_size=14, sub_size=11)
        if i < 5:
            arrow(s, x + Inches(1.85), Inches(2.37), x + Inches(2.07), Inches(2.37), color=TEAL)
    text(s, Inches(0.6), Inches(3.55), Inches(12.2), Inches(3.2), [
        "Gaze is implicit: it changes presentation and never issues a game command (avoids the Midas touch)",
        "Calibration: 9 fitting targets plus 4 validation targets that never enter the fit (\u2248 26 s)",
        "Quality from the validation error: good \u2264 8%, fair \u2264 15% of the screen width, poor above",
        "The interface adapts only with a fair or good calibration and confident samples (c \u2265 0.35)",
    ], size=17, bullets=True, spacing=12)

    # 12 Gaze adaptive UI
    s = base(prs, "Gaze-adaptive interface and heatmaps", "Methodology")
    picture(s, PAPER / "fig_gaze_hud_dimmed.png", Inches(0.6), Inches(1.4), w=Inches(4.0),
            caption="HUD fades while the eyes rest on the road")
    picture(s, PAPER / "fig_gaze_cue.png", Inches(0.6), Inches(4.25), w=Inches(4.0),
            caption="Eyes-on-road cue for an approaching obstacle")
    if HEATMAP.exists():
        picture(s, HEATMAP, Inches(4.95), Inches(1.4), w=Inches(4.9),
                caption="Real gaze heatmap from a live run (fair calibration, 26 of 29 samples usable)")
    text(s, Inches(10.1), Inches(1.4), Inches(2.75), Inches(5.4), [
        "Road dwell 1.0 s: HUD fades to 45%",
        "Look at the HUD 0.25 s: full opacity",
        "Off road 0.35 s with an obstacle \u2264 1.4 s away: lane pulses",
        "Per-run heatmaps and area-of-interest shares are logged",
    ], size=13.5, bullets=True, spacing=10)

    # 13 Arbiter + context
    s = base(prs, "Coordination and context-based content", "Methodology")
    text(s, Inches(0.6), Inches(1.4), Inches(5.9), Inches(5.4), [
        ("Adaptation arbiter", {"bold": True, "size": 19, "plain": True}),
        "Each channel has one owner: gaze \u2192 HUD and attention cue; expression \u2192 pace, difficulty, theme, encouragement",
        "Non-owners are refused; banner priority: safety > adaptive > informative",
        "Pace changes wait while the eyes-on-road warning is visible",
        "Every decision is logged, including refused and postponed ones",
    ], size=15.5, bullets=True, spacing=10)
    text(s, Inches(6.9), Inches(1.4), Inches(5.9), Inches(5.4), [
        ("Context awareness and hands-free CRUD", {"bold": True, "size": 19, "plain": True}),
        "Context = screen + identification mode + player + tracking state",
        "Same screen, different content for guest, Bluetooth and face-identified players",
        "Personal greeting: create, read, update and delete with hand signs and side steps",
        "Body leaves the frame \u2248 2 s: tracking-lost screen, run freezes, previous context restored",
    ], size=15.5, bullets=True, spacing=10)

    # 14 AR + camera features
    s = base(prs, "AR companion and camera features", "Methodology")
    text(s, Inches(0.6), Inches(1.4), Inches(5.9), Inches(5.4), [
        ("Unity AR (Vuforia)", {"bold": True, "size": 19, "plain": True}),
        "Virtual city track anchored to a printed image target",
        "Read-only run_state from the game about 10 times per second: lane, jump/slide, nearby objects, score",
        "Simulator when no game runs, labelled as a demo",
        "Limitation: one webcam cannot serve both AR and gesture control",
    ], size=15.5, bullets=True, spacing=10)
    text(s, Inches(6.9), Inches(1.4), Inches(5.9), Inches(5.4), [
        ("Camera and display features", {"bold": True, "size": 19, "plain": True}),
        "Start-up camera picker with live previews; camera changeable in Settings",
        "In-run camera view with lane thirds, so players see where they stand",
        "Two thumbs up toggles a lean debug view (lane and squat lines only)",
        "Sky and lit windows follow the laptop clock (dawn, morning, afternoon, evening, night)",
    ], size=15.5, bullets=True, spacing=10)

    # 15 Verification
    s = base(prs, "Implementation verification", "Evaluation")
    stats = [("111", "automated tests pass\n(2 image tests skipped)"), ("35 / 35", "skeleton templates ranked\ncorrectly (leave-one-out)"),
             ("85.7%", "accepted and correct\nat threshold 0.75"), ("0.999", "end-to-end swipe-left\nscore (simulated tracks)")]
    for i, (big, small) in enumerate(stats):
        x = Inches(0.6 + i * 3.08)
        rect(s, x, Inches(1.5), Inches(2.85), Inches(2.1), TEAL_LIGHT, None, MSO_SHAPE.ROUNDED_RECTANGLE, 0.08)
        text(s, x, Inches(1.65), Inches(2.85), Inches(0.9), big, size=36, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
        text(s, x, Inches(2.6), Inches(2.85), Inches(0.9), small, size=13, color=MUTED, align=PP_ALIGN.CENTER)
    text(s, Inches(0.6), Inches(3.95), Inches(12.2), Inches(2.9), [
        "Tests cover hub routing, face and expression logic, greeting CRUD, AR feed, gaze, object tracker, $1, camera features and cross-process integration",
        "Offline $1 results use selected recordings; they do not establish performance on unseen players or continuous video",
        "Early live check: FER+ rated a deliberate frown neutral (0.86\u20130.92); with blendshape tension the frown reached strained and assist turned on",
    ], size=16, bullets=True, spacing=12)

    # 16 Live measurements
    s = base(prs, "Live measurements (final sessions)", "Evaluation")
    chart = HERE / "fps_chart.png"
    fps_chart(chart)
    picture(s, chart, Inches(0.6), Inches(1.35), w=Inches(6.2),
            caption="Vision frame rate, 1280\u00d7720 webcam, all modules enabled")
    rows = [("Frame age when processed", "15\u201324 ms"),
            ("Gaze calibration (fair)", "9.5% and 11.0% of width (183 / 211 px)"),
            ("Usable gaze, fair calibration", "73\u2013100% of samples per run"),
            ("Stranger test (1 person)", "unknown, similarity 0.26; nobody signed in"),
            ("Enrolled developer", "recognised 16\u00d7, similarity 0.77\u20130.93"),
            ("$1 skeleton, one session", "21 accepted: 8 jump, 6 squat, 7 lean")]
    for i, (k, v) in enumerate(rows):
        y = Inches(1.4 + i * 0.74)
        rect(s, Inches(7.1), y, Inches(5.65), Inches(0.68), TEAL_LIGHT if i % 2 == 0 else WHITE)
        text(s, Inches(7.2), y, Inches(2.5), Inches(0.68), k, size=12.5, bold=True, anchor=MSO_ANCHOR.MIDDLE)
        text(s, Inches(9.7), y, Inches(3.0), Inches(0.68), v, size=12.5, anchor=MSO_ANCHOR.MIDDLE)
    text(s, Inches(7.1), Inches(5.95), Inches(5.65), Inches(0.9),
         "One developer and one stranger; not a user study. Attempts were not counted, so miss rates and delays were not measured. No live object action was logged.",
         size=11.5, color=MUTED)
    notes(s, "Before the change, pose, hands, objects, face and gaze ran one after another: about 4 fps during play. "
             "Moving capture, display, hands, objects and face to separate threads gave a median of 11.6 fps and a smooth 30 fps debug view.")

    # 17 Discussion
    s = base(prs, "Key findings", "Findings")
    text(s, Inches(0.6), Inches(1.4), Inches(12.2), Inches(5.4), [
        "Many perception channels can share one webcam if work is split across threads: at \u2248 4 fps the $1 recognizer accepted one action and no lean; at a median of 11.6 fps it accepted 21",
        "Face sign-in recognised the enrolled player and rejected a stranger, using conservative thresholds",
        "FER+ alone missed frowns; fusing blendshape tension relative to a personal baseline fixed that case",
        "Gaze quality depends on calibration: fair calibrations gave 73\u2013100% usable samples, a poor one 10%, so confidence gating is essential",
        "One arbiter with a single owner per channel keeps expression and gaze adaptation from conflicting",
        "The system works as designed; whether adaptation improves play is untested, as no user study was run",
    ], size=17, bullets=True, spacing=12)

    # 21 Limitations
    s = base(prs, "Limitations", "Findings")
    lims = [("Gaze accuracy", "Eye only 18.9\u201333.3 px wide; errors 9.5\u201385.5% of width; coarse areas only"),
            ("Calibration", "Fitted at one standing position; lane steps move the head; recalibration \u2248 26 s"),
            ("Lighting", "Back-light, dim rooms and glasses lower confidence for gaze, face and expression"),
            ("Face and expression", "Thresholds not tuned on a dataset; no liveness check; coarse expression states"),
            ("Objects and $1", "COCO classes only; ID switches; object templates synthetic and not measured live"),
            ("Hardware", "All models share one CPU; rate drops with every module active; slower laptops do worse"),
            ("No user study", "Measured on one developer and one stranger; effect of adaptation on players untested")]
    for i, (k, v) in enumerate(lims):
        y = Inches(1.4 + i * 0.77)
        rect(s, Inches(0.6), y, Inches(0.12), Inches(0.62), TEAL)
        text(s, Inches(0.85), y, Inches(3.0), Inches(0.62), k, size=15, bold=True, anchor=MSO_ANCHOR.MIDDLE)
        text(s, Inches(3.9), y, Inches(8.9), Inches(0.62), v, size=14.5, color=MUTED, anchor=MSO_ANCHOR.MIDDLE)

    # 22 Conclusion
    s = base(prs, "Conclusion and future work", "Conclusion")
    text(s, Inches(0.6), Inches(1.4), Inches(6.3), Inches(5.4), [
        ("Conclusion", {"bold": True, "size": 19, "plain": True}),
        "AYATLA combines body and hand control, $1 actions, object tracking, Bluetooth and face identification, context-based CRUD, AR and two adaptive interfaces under one hub, on one webcam stream",
        "Expression adaptation is cautious and only eases the pace; gaze is used only implicitly and only when confident",
        "111 tests pass; all modules run together at a median of 11.6 fps on one laptop webcam",
    ], size=15.5, bullets=True, spacing=11)
    text(s, Inches(7.2), Inches(1.4), Inches(5.6), Inches(5.4), [
        ("Future work", {"bold": True, "size": 19, "plain": True}),
        "Controlled study: adaptive vs. baseline, several participants, counterbalanced; heuristic evaluation",
        "Measure face identification error rates on a larger group; add liveness checks",
        "Gaze recalibration across lanes; compare with a dedicated eye tracker",
        "Second camera so AR and gesture control run together",
        "Live measurement of object actions",
    ], size=15.5, bullets=True, spacing=11)

    # 23 References
    s = base(prs, "Selected references", "References")
    refs = ["C. Lugaresi et al., \u201cMediaPipe: A framework for building perception pipelines,\u201d 2019.",
            "V. Bazarevsky et al., \u201cBlazePose: On-device real-time body pose tracking,\u201d 2020.",
            "J. O. Wobbrock, A. D. Wilson, Y. Li, \u201cGestures without libraries, toolkits or training ($1),\u201d UIST 2007.",
            "R.-D. Vatavu, L. Anthony, J. O. Wobbrock, \u201cGestures as point clouds ($P),\u201d ICMI 2012.",
            "J. Redmon et al., \u201cYou only look once,\u201d CVPR 2016.  Y. Zhang et al., \u201cByteTrack,\u201d ECCV 2022.",
            "Y. Zhong et al., \u201cSFace,\u201d IEEE TIP 2021.  E. Barsoum et al., \u201cFER+,\u201d ICMI 2016.",
            "L. F. Barrett et al., \u201cEmotional expressions reconsidered,\u201d Psychol. Sci. Public Interest, 2019.",
            "R. J. K. Jacob, \u201cWhat you look at is what you get,\u201d CHI 1990.  A. Kar, P. Corcoran, IEEE Access 2017.",
            "A. K. Dey, \u201cUnderstanding and using context,\u201d Pers. Ubiquitous Comput., 2001.",
            "R. T. Azuma, \u201cA survey of augmented reality,\u201d Presence, 1997.",
            "Full list: reference section of the paper."]
    text(s, Inches(0.6), Inches(1.4), Inches(12.2), Inches(5.5), refs, size=13.5, spacing=7)

    # 24 Thanks
    s = prs.slides.add_slide(prs.slide_layouts[6])
    rect(s, 0, 0, W, H, NAVY)
    rect(s, Inches(0.7), Inches(2.6), Inches(0.12), Inches(1.5), TEAL)
    text(s, Inches(1.05), Inches(2.45), Inches(11), Inches(1.0), "Thank you", size=54, bold=True, color=WHITE)
    text(s, Inches(1.05), Inches(3.45), Inches(11), Inches(0.7), "Questions and live demo", size=24, color=TEAL)
    text(s, Inches(1.05), Inches(5.6), Inches(11.4), Inches(0.8),
         "Anas Mohamed \u00b7 Lydia Wagdi \u00b7 Youssef Tarek \u00b7 Ahmed Walid \u00b7 Abdelrahman Mohamed \u00b7 Youssef Gamal",
         size=15, color=RGBColor(0xC9, 0xD3, 0xE0))

    prs.save(out)
    print(f"Wrote {out} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else OUT)

"""
expression_check.py - live view of the facial-expression estimate (no game).

    .venv\\Scripts\\python expression_check.py            (camera 0)
    .venv\\Scripts\\python expression_check.py --camera 1

Close the game first: this opens the webcam itself. Shows, for the largest
face, the 8 FER+ class probabilities, the 3 grouped values, the smoothed
(EMA) values and the stable state that the game would act on, using exactly
the thresholds in face_module.py. Nothing is saved. Press q to quit.

Use it to check how your own "strained" face scores before a demo, and to
collect real numbers for the paper.
"""
import argparse
import time

import cv2
import numpy as np

import face_module as fm


def bar(img, x, y, w, value, label, color, mark=None):
    cv2.rectangle(img, (x, y), (x + w, y + 18), (60, 60, 60), -1)
    cv2.rectangle(img, (x, y), (x + int(w * max(0.0, min(1.0, value))), y + 18), color, -1)
    if mark is not None:
        mx = x + int(w * mark)
        cv2.line(img, (mx, y - 3), (mx, y + 21), (255, 255, 255), 1)
    cv2.putText(img, f"{label} {value:.2f}", (x + w + 10, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1)


def main():
    ap = argparse.ArgumentParser(description="Live facial-expression estimate check")
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()
    a = fm.FaceAnalyzer(enable_identity=True, enable_expression=True)
    if not a.expression_enabled:
        print("Expression model not available:", "; ".join(a.problems))
        return
    cap = cv2.VideoCapture(args.camera)          # same as vision.py
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    print("Frown signal (blendshapes):", "ON" if a.landmarker is not None else "OFF - run download_models.py")
    print("Press q in the window to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera read failed")
            break
        frame = cv2.flip(frame, 1)
        now = time.time()
        a.process(frame, now, "PLAYING")          # exactly the game's pipeline
        smoother, probs = a.smoother, a.last_fer
        if a.last_face is not None:
            x, y, w, h = (int(v) for v in a.last_face[:4])
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 180, 60), 2)
            cv2.putText(frame, f"face {w}px", (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 180, 60), 2)
        panel = frame.copy()
        cv2.rectangle(panel, (0, 0), (560, 610), (20, 20, 20), -1)
        frame = cv2.addWeighted(panel, 0.75, frame, 0.25, 0)
        y = 30
        cv2.putText(frame, "FER+ classes (this frame)", (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        y += 14
        for i, name in enumerate(fm.FER_CLASSES):
            v = float(probs[i]) if probs is not None else 0.0
            bar(frame, 16, y, 300, v, name, (200, 160, 90))
            y += 24
        gated = probs is not None and float(np.max(probs)) >= fm.CONFIDENCE_GATE
        cv2.putText(frame, f"confidence gate {fm.CONFIDENCE_GATE}: {'used' if gated else 'IGNORED'}",
                    (16, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 220, 120) if gated else (90, 90, 230), 1)
        y += 34
        # frown signal from blendshapes
        if a.landmarker is None:
            cv2.putText(frame, "frown signal OFF (face_landmarker.task missing)", (16, y + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (90, 90, 230), 1)
            y += 24
        else:
            t = a.last_tension if a.last_tension is not None else 0.0
            base = a.baseline.level
            bar(frame, 16, y, 300, t, "tension (brow/frown/press)", (80, 120, 255),
                mark=min(1.0, base + fm.TENSION_MARGIN))
            y += 24
            cv2.putText(frame, f"your resting level {base:.2f} (line = resting + margin)  "
                               f"samples {len(a.baseline.values)}", (16, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (200, 200, 200), 1)
            y += 22
            bar(frame, 16, y, 300, a.last_evidence or 0.0, "frown evidence", (80, 120, 255))
            y += 30
        g = fm.fuse_groups(probs, a.last_evidence) or {k: 0.0 for k in fm.GROUP_ORDER}
        cv2.putText(frame, "fused (frame) / smoothed EMA  | line = switch-on level", (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        y += 12
        for k, col in zip(fm.GROUP_ORDER, ((90, 200, 90), (180, 180, 180), (80, 120, 255))):
            on = {"positive": fm.POSITIVE_ON, "strained": fm.STRAINED_ON}.get(k)
            bar(frame, 16, y, 140, g[k], "", col)
            bar(frame, 200, y, 140, smoother.ema[k], k, col, mark=on)
            y += 24
        cv2.putText(frame, f"STATE: {smoother.state.upper()}", (16, y + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (80, 120, 255) if smoother.state == "strained" else (255, 255, 255), 2)
        cv2.putText(frame, f"strained needs EMA > {fm.STRAINED_ON} for {fm.STRAINED_ON_SECONDS:.0f} s",
                    (16, y + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.imshow("AYATLA expression check (q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

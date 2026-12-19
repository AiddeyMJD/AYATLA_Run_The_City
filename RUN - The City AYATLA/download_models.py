"""
download_models.py - fetch the three ONNX models used by face_module.py.

    python download_models.py            download missing models into models/
    python download_models.py --check    only check the files that are there

Models (all loaded with OpenCV, no extra pip packages):
    face_detection_yunet_2023mar.onnx   YuNet face detector   (OpenCV Zoo)
    face_recognition_sface_2021dec.onnx SFace face recognizer (OpenCV Zoo)
    emotion-ferplus-8.onnx              FER+ expression model (ONNX Model Zoo)
    face_landmarker.task                MediaPipe face blendshapes (Google)

The models are NOT committed to git (see .gitignore). After a download the
SHA-256 of each file is written to models/MODELS.sha256 so the team can check
that everyone runs the same files (compare that file between laptops).
If a download fails (e.g. a blocked network), download the file in a browser
from the page in PAGES and put it in models/ yourself.
"""

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

# GitHub "raw" links; the files are stored with Git LFS, so GitHub redirects
# to media.githubusercontent.com, which urllib follows.
MODELS = {
    "face_detection_yunet_2023mar.onnx":
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "face_recognition_sface_2021dec.onnx":
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
    "emotion-ferplus-8.onnx":
        "https://github.com/onnx/models/raw/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx",
    "face_landmarker.task":
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
}
PAGES = {
    "face_detection_yunet_2023mar.onnx": "https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet",
    "face_recognition_sface_2021dec.onnx": "https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface",
    "emotion-ferplus-8.onnx": "https://github.com/onnx/models/tree/main/validated/vision/body_analysis/emotion_ferplus",
    "face_landmarker.task": "https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker",
}
MIN_BYTES = 100_000     # an LFS pointer or an HTML error page is far smaller than any model


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def loads_in_opencv(name, path):
    if name.endswith(".task"):                     # MediaPipe model, not OpenCV
        try:
            from face_module import FaceAnalyzer
            FaceAnalyzer._make_landmarker(path)
            return True, "loads in MediaPipe"
        except Exception as exc:
            return False, f"MediaPipe cannot load it: {exc}"
    try:
        import cv2
    except ImportError:
        return True, "OpenCV not installed here - load test skipped"
    try:
        if name.startswith("face_detection"):
            cv2.FaceDetectorYN.create(str(path), "", (320, 320))
        elif name.startswith("face_recognition"):
            cv2.FaceRecognizerSF.create(str(path), "")
        else:
            cv2.dnn.readNetFromONNX(str(path))
        return True, "loads in OpenCV"
    except Exception as exc:
        return False, f"OpenCV cannot load it: {exc}"


def download(name, url):
    dest = MODEL_DIR / name
    tmp = dest.with_suffix(".part")
    print(f"downloading {name} ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "AYATLA-setup"})
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 16)
            if not chunk:
                break
            f.write(chunk)
    if tmp.stat().st_size < MIN_BYTES:
        tmp.unlink()
        raise OSError("received a tiny file (LFS pointer or error page), not the model")
    tmp.replace(dest)


def main():
    ap = argparse.ArgumentParser(description="Download AYATLA face/expression models")
    ap.add_argument("--check", action="store_true", help="do not download, only check")
    args = ap.parse_args()
    MODEL_DIR.mkdir(exist_ok=True)
    ok_all, lines = True, []
    for name, url in MODELS.items():
        path = MODEL_DIR / name
        if not path.exists() and not args.check:
            try:
                download(name, url)
            except OSError as exc:
                print(f"  FAILED: {exc}\n  Download it in a browser from {PAGES[name]}\n  and save it as {path}")
        if not path.exists():
            ok_all = False
            print(f"[missing] {name}")
            continue
        ok, note = loads_in_opencv(name, path)
        ok_all &= ok
        digest = sha256(path)
        lines.append(f"{digest}  {name}")
        print(f"[{'ok' if ok else 'BAD'}] {name}  {path.stat().st_size / 1e6:.1f} MB  sha256 {digest[:16]}...  {note}")
    if lines:
        (MODEL_DIR / "MODELS.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("All models ready." if ok_all else "Some models are missing: face features stay off until they are added.")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())

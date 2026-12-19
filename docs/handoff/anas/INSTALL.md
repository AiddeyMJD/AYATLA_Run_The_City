# Installation — YOLO dependencies

Work inside the existing project venv. Do **not** create a second OpenCV package (`opencv-python`); the project already uses `opencv-contrib-python`.

## Option A — Setup.bat (recommended)

1. Open `RUN - The City AYATLA/`
2. Double-click `Setup.bat` (re-runs `pip install -r requirements.txt`)
3. First successful YOLO run downloads `yolo26n.pt` automatically

## Option B — Manual

```bat
cd "RUN - The City AYATLA"
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Verify

```bat
.venv\Scripts\python -c "from ultralytics import YOLO; print('ultralytics OK')"
.venv\Scripts\python -c "from yolo_tracker import YoloTracker; print('yolo_tracker OK')"
```

## Conflict fix (important)

Ultralytics may try to install `opencv-python` and/or upgrade `numpy` to 2.x. That breaks MediaPipe 0.10.21. After installing ultralytics, run:

```bat
.venv\Scripts\python -m pip uninstall -y opencv-python
.venv\Scripts\python -m pip install "numpy==1.26.4"
```

Confirm OpenCV still comes from `opencv-contrib-python`:

```bat
.venv\Scripts\python -c "import cv2; print(cv2.__file__)"
```

## Notes

- Python **3.10–3.12** (MediaPipe 0.10.21 constraint)
- Torch is pulled in by Ultralytics (large download on first install)
- First model download needs internet once; weights are cached locally afterwards
- Preferred weights: `yolo26n.pt` (auto fallback to `yolo11n.pt` / `yolov8n.pt`)
- CPU is supported; GPU is optional and faster if available

# Integration checklist for Tiko

**From:** Anas  
**Branch name to use in team GitHub:** `feature/yolo-tracking`

## Merge / integrate these files

All files are in `01_Code/source/` of this package. Copy them into `RUN - The City AYATLA/`:

1. **Add** `yolo_tracker.py`
2. **Update** `vision.py` (YOLO hooks; existing gestures unchanged)
3. **Update** `hub.py` — ensure `FORWARDED` includes `"objects"`
4. **Update** `requirements.txt` — includes `ultralytics>=8.3.0`
5. **Update** `VISION_README.md` (docs)

## Runtime dependency

After merge, every machine must reinstall deps:

```bat
Setup.bat
```

or

```bat
.venv\Scripts\python -m pip install -r requirements.txt
```

First YOLO run downloads `yolo26n.pt`.

## Smoke checks after integration

1. `AYATLA.bat` still launches hub + vision + bluetooth + game
2. Vision debug window shows YOLO boxes when a person/object is visible
3. `--no-yolo` still runs the previous MediaPipe-only behaviour
4. Hub forwards `objects` (Youssef / Lydia clients can subscribe)

## Paper assembly (Anas → you)

Insert from `05_Research_Paper/`:

- Related work subsection on YOLO / tracking / CV-HCI
- Methodology subsection on object detection and tracking
- References listed in `REFERENCES.md` (IEEE style)

Title (agreed):  
**AYATLA: A Multimodal, Context-Aware and Adaptive Hands-Free Gaming System.**

You own abstract, architecture glue, IEEE formatting, and plagiarism report (≤10%).

## Do not expect from Anas

- Face ID / emotion adaptation (your code)
- Final Unity / ANOVA / heuristics (Lydia)
- $1 object/skeleton recognition (Youssef)
- Gaze heatmap (Abdo)
- Context CRUD (Ahmed)

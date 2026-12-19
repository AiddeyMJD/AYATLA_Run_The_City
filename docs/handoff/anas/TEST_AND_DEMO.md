# Testing and demonstration — YOLO tracking

## Quick demo (no hub)

Shows the debug window with boxes, class names, confidence, track IDs and trajectories. Prints JSON to the console.

```bat
cd "RUN - The City AYATLA"
.venv\Scripts\python vision.py --no-hub
```

**What to show the grader**
1. Stand in front of the camera → a `person` box with a stable `track_id`
2. Hold a bottle / phone / cup / book → class label + confidence appear
3. Move the object → the polyline trajectory updates while the same `track_id` persists
4. Console / hub consumer shows `{"type":"objects", ...}` each frame

Press `q` to quit.

## Full system demo

```bat
cd "RUN - The City AYATLA"
AYATLA.bat
```

Or: hub + vision + bluetooth + game via `run_ayatla.py`.

Confirm:
- Existing gestures still work (lanes, squat, jump, thumbs-up)
- YOLO overlay is visible in the vision debug window
- Another process listening on the hub receives `type: objects` (see Youssef interface doc)

## Hub listen smoke test

Terminal 1:

```bat
.venv\Scripts\python hub.py
```

Terminal 2:

```bat
.venv\Scripts\python vision.py
```

Terminal 3 (optional listener):

```bat
.venv\Scripts\python -c "import json,socket; from common import HOST,PORT,recv_msgs,send_msg; s=socket.create_connection((HOST,PORT)); send_msg(s,{'type':'hello','role':'game'});
for m in recv_msgs(s):
  if m.get('type')=='objects':
    print(json.dumps({k:m[k] for k in ('type','frame_id','objects') if k in m}, indent=2)[:800]); break"
```

## Rubric checklist (1 mark)

| Requirement | How it is demonstrated |
|---|---|
| Real-time object detection | Live webcam overlay |
| Object classification | COCO class name on each box |
| Bounding boxes + confidence | Drawn + in hub JSON |
| Persistent tracking IDs | Stable `track_id` across frames |
| Coordinates across frames | `centroid` / `bbox_xyxy` each frame |
| Movement trajectories | Polyline + `trajectory` / `trajectory_norm` arrays |

## Disable / fallback

```bat
.venv\Scripts\python vision.py --no-yolo
```

If Ultralytics fails to import, vision prints a warning and continues with MediaPipe only.

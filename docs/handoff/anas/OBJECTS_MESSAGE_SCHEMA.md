# Object tracking interface for Youssef ($1 action recognition)

**From:** Anas (YOLO tracking)  
**For:** Youssef (object-based $1 recognizer)  
**Transport:** AYATLA hub TCP JSON-lines (`127.0.0.1:5000`)  
**Message type:** `objects` (forwarded by `hub.py` to all registered clients)

## How to consume

1. Connect like any other client and send hello (role can be `"game"` today, or a new role once Tiko extends `ROLES` if needed).
2. Ignore unrelated types; handle `type == "objects"`.
3. For each object you care about, read `trajectory` (pixels) or `trajectory_norm` (0..1).
4. Feed the trajectory points into your $1 / DollarPy object recognizer as a stroke.
5. Use `track_id` to keep one recognizer buffer per physical object.

## Schema

```json
{
  "type": "objects",
  "frame_id": 12345,
  "timestamp": 1734370000.12,
  "image_size": {"w": 1280, "h": 720},
  "objects": [
    {
      "track_id": 3,
      "class_id": 39,
      "class_name": "bottle",
      "confidence": 0.87,
      "bbox_xyxy": [100.0, 200.0, 180.0, 360.0],
      "centroid": [140.0, 280.0],
      "cx_norm": 0.1094,
      "cy_norm": 0.3889,
      "bbox_norm": [0.0781, 0.2778, 0.1406, 0.5],
      "trajectory": [[138.0, 275.0], [139.0, 277.0], [140.0, 280.0]],
      "trajectory_norm": [[0.1078, 0.3819], [0.1086, 0.3847], [0.1094, 0.3889]],
      "age_frames": 12
    }
  ]
}
```

## Field notes

| Field | Use for $1 |
|---|---|
| `track_id` | Persistent ID across frames — one stroke buffer per ID |
| `class_name` | Optional filter (e.g. only `bottle` / `cell phone`) |
| `confidence` | Optional gate (e.g. ignore < 0.4) |
| `trajectory` | Pixel centroids, oldest → newest (max ~32) |
| `trajectory_norm` | Same path in normalized image coords (preferred for scale invariance) |
| `timestamp` | Align with your gesture window |
| `age_frames` | Ignore brand-new tracks until stable (e.g. age >= 5) |

## Suggested consumption pattern (pseudo)

```
on objects message:
  for obj in message.objects:
    if obj.class_name == "person":
      continue   # skeleton $1 is separate
    if obj.confidence < 0.4 or obj.age_frames < 5:
      continue
    buffer[obj.track_id].append_points(obj.trajectory_norm)
    if buffer_ready(obj.track_id):
      label, score = dollar1_recognize(buffer[obj.track_id])
      emit_action(label, score, track_id=obj.track_id)
```

## Classes Anas tracks

`person`, `sports ball`, `bottle`, `cup`, `mouse`, `remote`, `keyboard`, `cell phone`, `book`

## Important

- Anas does **not** open a second camera. Trajectories come from the vision process.
- Anas does **not** implement $1 for objects — that remains your module.
- Existing skeleton gestures remain separate MediaPipe / DollarPy paths in `vision.py`.

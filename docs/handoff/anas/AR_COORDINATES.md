# Detected object coordinates for Lydia (Unity AR)

**From:** Anas (YOLO tracking)  
**For:** Lydia (Unity AR object display)  
**Message:** Hub `type: "objects"` (same payload Youssef uses)

## What you can use

Each tracked object includes both pixel and normalized coordinates:

| Field | Meaning |
|---|---|
| `bbox_xyxy` | Pixel box `[x1, y1, x2, y2]` in the mirrored vision frame |
| `centroid` | Pixel center `[x, y]` |
| `bbox_norm` | Box in 0..1 image space `[x1, y1, x2, y2]` |
| `cx_norm`, `cy_norm` | Centroid in 0..1 image space |
| `image_size.w` / `.h` | Current frame size (typically 1280×720) |
| `track_id` | Stable ID while the object remains tracked |
| `class_name` | COCO label for choosing which AR prefab to spawn |

## Recommended for AR placement

Prefer **normalized** fields so Unity does not depend on a fixed resolution:

```text
screen_x = cx_norm * canvas_width
screen_y = cy_norm * canvas_height
```

Origin note: OpenCV / vision uses **top-left** origin with **y downward**. Unity UI often has bottom-left or center origins — flip/convert `cy_norm` if needed (`1.0 - cy_norm`).

## Camera sharing

Do **not** open another webcam from Unity for the same detection pipeline. Consume the hub `objects` stream that vision already publishes from the shared MediaPipe/YOLO camera.

## Scope boundary

Anas provides coordinates and class labels only. Spawning / rendering the AR object in Unity is your Phase IV task.

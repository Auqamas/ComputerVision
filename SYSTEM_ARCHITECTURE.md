# SYSTEM ARCHITECTURE — Kitchen SOP Compliance

## Runtime topology

```
Browser (Flask templates, SVG status icons)
   │  session cookie + CSRF
   ▼
Flask app.py (threaded)
   ├─ SQLite sop_database.db
   ├─ FrameHub pool (one OpenCV capture per source)
   ├─ DetectionEngine per camera (shared by all viewers)
   │  └─ LineTracker (camera-local IDs + PPE smoothing)
   ├─ YOLOv8n person model (CPU)
   └─ PPE specialists (hairnet, gloves, apron, face mask)
```

## Detection pipeline (per enabled camera stream)

1. `FrameHub` reads frames on a background thread and numbers each successful capture.
2. `DetectionEngine` analyses each selected frame once, skipping intermediate captures if inference
   is slower than the camera. It clears results if frames or inference become unavailable.
3. `raw_detect` finds eligible people before running the PPE specialists. Each item takes
   both presence and absence evidence from the first loaded model that supports it.
4. `LineTracker` assigns PPE to individual people and applies confirmation and recovery thresholds.
   It remembers IDs briefly after someone leaves, without counting unseen people as live.
5. Confirmed violations save an incident and evidence JPEG, with a cooldown per tracked chef and item.
6. `/cameras/<id>/stream` sends multipart MJPEG; `/api/cameras/<id>/live` feeds the SVG status strip.

## AuthZ

- Admin: all cameras, users, SOP rules.
- Operator: owned cameras / incidents only.
- Evidence routes require matching incident ownership.

## Honesty constraints

- Unsupported PPE classes are never marked detected.
- Dashboard numbers come from DB health/alerts, not sample fixtures.

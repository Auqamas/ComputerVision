# SYSTEM ARCHITECTURE — Kitchen SOP Compliance

## Runtime topology

```
Browser (Manrope/Sora SaaS UI)
   │  session cookie + CSRF
   ▼
Flask app.py (threaded)
   ├─ SQLite sop_database.db
   ├─ FrameHub pool (one OpenCV capture per source)
   ├─ LineTracker per stream (Chef IDs + PPE smoothing)
   ├─ YOLOv8n person model (CPU)
   └─ Custom PPE model (Glove, Hairnet only)
```

## Detection pipeline (per enabled camera stream)

1. `FrameHub` reads frames on a background thread; health → cameras table.
2. `generate_frames` pulls latest frame, optionally pauses detection.
3. Every `DETECT_STRIDE` frames: `raw_detect` → people + Hairnet + Glove.
4. `LineTracker.update` associates PPE per person; statuses UNKNOWN→PENDING→COMPLIANT/VIOLATION.
5. Confirmed VIOLATION rows write `alerts` (+ evidence JPEG) with cooldown dedupe.
6. Overlay JPEG streamed as multipart MJPEG.

## AuthZ

- Admin: all cameras, users, SOP rules.
- Operator: owned cameras / incidents only.
- Evidence routes require matching incident ownership.

## Honesty constraints

- Unsupported PPE classes are never marked detected.
- Dashboard numbers come from DB health/alerts, not sample fixtures.

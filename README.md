# Kitchen SOP Compliance Monitoring System

University Computer Vision project for live kitchen PPE compliance monitoring.

**Supported PPE classes in the current weights**

| Model class | Display name | Status |
|-------------|--------------|--------|
| Hairnet | Net Cap | Detected |
| Glove | Gloves | Detected |
| Other caps / apron / mask | — | **Not configured** (weights do not include them) |

## Stack

- Python 3.12+, Flask, OpenCV, Ultralytics YOLOv8, SQLite
- Person model: `yolov8n.pt`
- PPE model: `noheadcapmissingdataset.pt`

## Quick start (Windows)

```powershell
cd "D:\Xelpr\Computer Vision"
python -m pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000`

Default first login (change after sign-in):

- Username: `admin`
- Password: `Admin@1234`

Optional: copy `.env.example` values into your environment. `FLASK_SECRET_KEY` overrides `instance/secret.key`.

## Main pages

- `/` — Kitchen floor dashboard (live cameras + stats from DB/live health)
- `/cameras` — Add webcam / IP / RTSP / HTTP streams, discover, test
- `/breaches` — Incident desk (acknowledge / resolve / CSV export)
- `/analytics` — Breach charts and station/camera breakdowns (DB-backed)
- `/sop-rules` — Admin SOP thresholds and PPE policy (model honesty)
- `/account` — Password + user management (admin)

## Testing

```powershell
python -m pip install pytest requests
python -m pytest tests/ -q
```

These tests are **simulated** (no camera hardware required). Real webcam/model validation still needs a live demo.

## Notes

- Camera passwords are never sent to the browser in discover results or public camera JSON.
- Resolving a breach updates status only; history is preserved.
- Evidence snapshots are stored under `evidence/YYYY-MM-DD/camera_<id>/` and served only to authorized users.
- Do not delete `sop_database.db` or overwrite model `.pt` files.

See `PROJECT_AUDIT.md` and `DEVELOPMENT_PROGRESS.md` for phased status.

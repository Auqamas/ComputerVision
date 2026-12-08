# Kitchen SOP Compliance Monitoring System

University Computer Vision project for live kitchen PPE compliance monitoring.

**Kitchen SOP items**

The app can enforce four items per chef: **Net Cap (hairnet), Gloves, Apron, Face Mask**. An item is
checked only when the loaded PPE weights contain a class for it; otherwise it is shown as
**not configured**.

| PPE weights | Net Cap | Gloves | Apron | Face Mask |
|-------------|---------|--------|-------|-----------|
| **Live ensemble (default)** | `kitchen_sop_ppe.pt` (Khawla) | `kitchen_sop_ppe.pt` (Khawla) | `models/hf_apron_best.pt` | `models/hf_safetyvision_v2_best.pt` |
| `noheadcapmissingdataset.pt` alone (legacy fallback) | Detected | Detected | Not configured | Not configured |
| Single 4-class file from `train_ppe_model.py` / Colab | Depends on the dataset — replaces the auxiliaries when present | | | |

The fourth SOP item is **Face Mask**. The app merges boxes from every loaded weight file; an item is
only enforced when a class for it is present. Author-reported metrics (not measured on your kitchen
video): Khawla gloves/hairnet mAP50 ≈ 0.973; SafetyVision overall mAP50 ≈ 0.787 (mask precision is
weaker). Set `PPE_AUX_MODELS=-` to disable auxiliaries, or a `;`-separated path list to override them.

## Stack

- Python 3.12+, Flask, OpenCV, Ultralytics YOLOv8, SQLite
- Chef/person model: `yolov8n.pt`, restricted to its `person` class. Non-wearable COCO classes
  such as knife, bowl, cup and phone are disabled.
- PPE model: `models/kitchen_sop_ppe.pt` if it exists, otherwise `noheadcapmissingdataset.pt`
  (override with the `PPE_MODEL_PATH` environment variable; `PPE_IMGSZ=480` trades some accuracy for
  ~35 % faster CPU inference)
- One background `DetectionEngine` per camera runs the models; viewers only draw its latest result,
  so streams stay smooth on a CPU. The strip under each camera (`/api/cameras/<id>/live`) shows
  chefs, compliant/violation counts and only the four PPE items as Icon: (worn/total), refreshed
  every second.

## Training the 4-item PPE model

```powershell
# Roboflow Universe dataset with mask / apron / gloves / hairnet (needs a free Roboflow API key)
$env:ROBOFLOW_API_KEY = "<your key>"
python train_ppe_model.py --roboflow sahanaworkspace/kitchen_ppe-zwcwd/1

# or a YOLOv8-format ZIP downloaded in the browser, or an unpacked dataset
python train_ppe_model.py --zip D:\Downloads\kitchen_ppe.zip
python train_ppe_model.py --data D:\datasets\kitchen_ppe\data.yaml
```

Useful options: `--epochs 30`, `--imgsz 640`, `--fraction 0.1` (train on 10% of the images),
`--resume` (continue an interrupted run), `--min-map50 0.5` (weights below this are not installed).

This machine has no CUDA GPU, so local training runs on the CPU: about 6 s per batch of 16 at 640 px,
roughly 4 hours per epoch on the full 42k-image dataset.

**Recommended: train on a free Colab GPU.** Upload `colab_train_ppe_model.ipynb` at
[colab.research.google.com](https://colab.research.google.com) (File > Upload notebook), choose
Runtime > Change runtime type > T4 GPU, then Runtime > Run all. It runs the same `train_ppe_model.py`,
keeps checkpoints in Google Drive so a disconnect can be resumed, and downloads
`kitchen_sop_ppe_model.zip`. Unzip both files into `models\` in this folder and restart the app.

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
- `/sop-rules` — Admin: which of the four items are required, thresholds, and what the loaded weights can detect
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

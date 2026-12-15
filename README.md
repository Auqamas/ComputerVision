# Kitchen SOP Compliance Monitoring System

Real-time computer vision web application that monitors **hairnets (net caps)**, **gloves**, **aprons**, and **face masks** on live kitchen cameras using **Flask**, **OpenCV**, **YOLOv8**, and **SQLite**.

Staff can monitor the live camera wall and review confirmed SOP breaches with saved evidence frames; administrators can manage cameras, toggle per-item PPE rules, and manage user accounts.

## Features

- **4-item live PPE detection:** Person detection + 3 specialist YOLOv8 models running together for Net Cap, Gloves, Apron, and Face Mask.
- **Multi-chef tracking:** Independent per-person tracking (`Chef 1`, `Chef 2`, ...) with temporal smoothing to reduce single-frame flicker.
- **Multi-camera support:** Works with local webcams (`device 0`, etc.) and RTSP / HTTP IP camera streams.
- **Incident & evidence workflow:** Automatically saves JPEG snapshots on confirmed breaches, supports acknowledge/resolve status tracking, and exports CSV reports.
- **Role-based access:** Separate `admin` and `operator` views with CSRF protection and SQLite migrations.

## Quick Start

Requires **Python 3.12** (recommended) and an internet connection for the first-time dependency and model setup. Once downloaded, local webcams work completely offline.

### Windows (PowerShell)

```powershell
git clone https://github.com/Auqamas/ComputerVision.git
cd ComputerVision
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe setup_models.py
.\.venv\Scripts\python.exe app.py
```

### macOS / Linux

```bash
git clone https://github.com/Auqamas/ComputerVision.git
cd ComputerVision
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python setup_models.py
python app.py
```

Open **[http://127.0.0.1:5000](http://127.0.0.1:5000)** in your browser.

- **Default login (fresh DB):** `admin` / `Admin@1234`
- Change the password under **Account**, or override bootstrap credentials with environment variables shown in [`.env.example`](.env.example) before the first run.
- `setup_models.py` downloads the pinned upstream weights (~146 MB total when `models/kitchen_sop_mask.pt` is present) and verifies SHA-256 checksums.

## Model Ensemble & Accuracy

The app runs four lightweight/specialist YOLOv8 checkpoints together and merges detections by PPE ownership:

| SOP Role | Checkpoint | Classes Used | Size | Reported / Measured Val Metric |
| --- | --- | --- | --- | --- |
| Person | `yolov8n.pt` ([Ultralytics YOLOv8n](https://github.com/ultralytics/assets/releases/tag/v8.3.0)) | `person` | 6.2 MB | Standard COCO person detector |
| Net Cap & Gloves | `models/kitchen_sop_ppe.pt` ([KhawlaQuraan v3](https://huggingface.co/KhawlaQuraan/hairnet-gloves-yolov8-finetuned-v3)) | `Hairnet`, `Glove`, absences | 83.7 MB | `mAP50 = 0.973` (author val) |
| Apron | `models/hf_apron_best.pt` ([Yasir-Bhatti](https://huggingface.co/Yasir-Bhatti/apron-detector)) | `apron`, `no_apron` | 49.7 MB | `mAP50 = 0.965` (author val) |
| Face Mask | `models/kitchen_sop_mask.pt` (fine-tuned YOLOv8n) | `Mask`, `NO-Mask` | 5.9 MB | **`mAP50 = 0.888`** (150 held-out real images) |

### Face Mask Model Improvement (`models/kitchen_sop_mask.pt`)

Fine-tuned on 703 real public online labeled images from [`hmnshudhmn24/face-mask-detection`](https://huggingface.co/datasets/hmnshudhmn24/face-mask-detection) plus 272 synthetic kitchen-lighting augmented `NO-Mask` training images (warm tungsten / cool fluorescent casts, mild camera blur, horizontal flips), evaluated on 150 strictly held-out real images (`imgsz=640`, `conf=0.38`):

| Model | `Mask` F1 | `NO-Mask` F1 | Overall `mAP50` | CPU Latency |
| --- | --- | --- | --- | --- |
| Previous fallback (`hf_safetyvision_v2_best.pt`) | `0.229` | `0.199` | — | `149.7 ms/img` |
| **Trained `models/kitchen_sop_mask.pt`** | **`0.885`** | **`0.830`** | **`0.888`** | **`74.0 ms/img`** (2x faster) |

> Override model paths anytime with `PPE_MODEL_PATH` (primary weights) and `PPE_AUX_MODELS` (semicolon-separated auxiliary list, or `-` to disable auxiliaries). Any required SOP item unsupported by the loaded weights is explicitly marked **Not checked**.

## How to Use

1. Go to **Camera setup** and add your webcam (device `0` is usually the built-in camera) or an IP camera stream.
2. Check **SOP rules** and confirm all four items show **Checked live**.
3. Open **Live cameras** and select your camera feed. Frame the chef so head, torso, and hands are visible.
4. Remove and put back one PPE item, allowing a few detector cycles for temporal confirmation.
5. Open **Breaches** to inspect evidence snapshots, acknowledge/resolve incidents, or export CSV logs.

## Verification & Tests

Run the automated test suite and end-to-end smoke test:

```powershell
python -m pytest -q
python verify_demo.py
```

- `pytest` verifies compliance rules, temporal smoothing, tracker behavior, auth/CSRF, and model path resolution in an isolated temporary database.
- `verify_demo.py` checks a fresh DB, login, pages, camera setup, pause/resume, and real CPU inference with the installed weights.

## Training Custom Models

Retrain the face-mask detector from online labeled images + synthetic kitchen-lighting augmentations (no API key required):

```powershell
python train_ppe_model.py --hf-face-mask --epochs 8 --imgsz 512 --batch 16 --output models/kitchen_sop_mask.pt
```

Train on your own YOLO-format dataset:

```powershell
python train_ppe_model.py --data path/to/data.yaml
```

For GPU training, use the included [`colab_train_ppe_model.ipynb`](colab_train_ppe_model.ipynb) notebook.

## Project Structure

```text
.
├── app.py                        # Flask web app, camera hub, tracker, and detection engine
├── ppe_registry.py               # Canonical PPE class mapping and specialist registry
├── setup_models.py               # Downloads & SHA-256 verifies upstream YOLOv8 weights
├── train_ppe_model.py            # Local/HF/Roboflow YOLO fine-tuning CLI
├── verify_demo.py                # End-to-end smoke check (DB, routes, CPU inference)
├── colab_train_ppe_model.ipynb   # Google Colab GPU training notebook
├── models/
│   ├── kitchen_sop_mask.pt       # Fine-tuned Face Mask / NO-Mask model (5.9 MB)
│   ├── kitchen_sop_mask.json     # Face Mask training & validation metrics
│   └── kitchen_sop_ppe.json      # Active ensemble summary
├── templates/                    # Jinja2 HTML views
├── static/                       # CSS, JS, and SVG icons
├── tests/                        # Pytest compliance & regression test suite
├── SYSTEM_ARCHITECTURE.md        # Pipeline & runtime architecture overview
└── DATABASE_SCHEMA.md            # SQLite schema and migration history
```

## Notes & Limitations

- Real-world kitchen CCTV accuracy depends on camera angle, lighting, distance, and occlusion. Always spot-check evidence snapshots before taking action.
- Heavy occlusion or out-of-frame hands/heads can still cause false alerts; gloves detection checks visible hands and does not independently guarantee both hands are in frame.
- Leave `PPE_IMGSZ=640` initially; lowering it reduces CPU latency at the expense of small-object recall.

## Documentation

- [System Architecture](SYSTEM_ARCHITECTURE.md)
- [Database Schema](DATABASE_SCHEMA.md)

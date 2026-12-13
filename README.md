# Kitchen SOP Compliance Monitoring System

A university computer vision project that monitors hairnets, gloves, aprons, and face masks
on live kitchen cameras. It uses Flask, OpenCV, YOLOv8 and SQLite. Staff can watch the live
camera wall and review confirmed incidents; administrators can configure cameras, PPE rules
and accounts.

## Run the submission on Windows

Extract the ZIP, open PowerShell in `Kitchen-SOP`, and use Python 3.12:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe setup_models.py
.\.venv\Scripts\python.exe verify_demo.py
.\.venv\Scripts\python.exe app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000). A fresh local database starts with
`admin` / `Admin@1234`; change it in Account or use the bootstrap settings in `.env.example`
before the first run. Existing accounts, cameras and history are not reset. The first
dependency and model installs need internet; once installed, a local webcam works offline.
Model downloads total about 169 MB. Run setup before the demo if the venue has unreliable internet.

## Demonstrate the application

1. In **Camera setup**, add a webcam (device `0` is often the built-in camera) or enter an IP stream.
2. Open **Live cameras**, then open the individual camera. Frame the chef so their head, torso
   and hands are visible. In **SOP rules**, confirm that all four items say **Checked live**.
3. Hold still long enough for the first check. Show one required item being removed and put
   back, allowing several detector cycles in each state. Repeat with a second chef to demonstrate
   that tracking and alerts are independent.
4. Open **Breaches** to review evidence, acknowledge or resolve an incident, or export the CSV.
   The app needs an open live stream to analyse that camera.

## Model sources and training results

- Person: [Ultralytics YOLOv8n](https://github.com/ultralytics/assets/releases/tag/v8.3.0).
- Net cap and gloves: [KhawlaQuraan Hairnet/Gloves v3](https://huggingface.co/KhawlaQuraan/hairnet-gloves-yolov8-finetuned-v3) (`mAP50 = 0.973` on author validation).
- Apron: [Yasir-Bhatti Apron Detector](https://huggingface.co/Yasir-Bhatti/apron-detector) (`mAP50 = 0.965` on author validation).
- Face mask (`models/kitchen_sop_mask.pt`, 6.2 MB): Fine-tuned YOLOv8n (`Mask` / `NO-Mask`) trained on 703 real public online labeled images from [`hmnshudhmn24/face-mask-detection`](https://huggingface.co/datasets/hmnshudhmn24/face-mask-detection) plus 272 synthetic kitchen-lighting augmented `NO-Mask` images (warm tungsten / cool fluorescent casts, mild camera blur, horizontal flips) and evaluated on 150 strictly held-out real images (`imgsz=640`, `conf=0.38`):
  - **Previous `hf_safetyvision_v2_best.pt`:** `Mask` F1 = `0.229`, `NO-Mask` F1 = `0.199` (`149.7 ms/img` CPU)
  - **Trained `models/kitchen_sop_mask.pt`:** `Mask` F1 = **`0.885`** (`P=0.929, R=0.845, mAP50=0.922`), `NO-Mask` F1 = **`0.830`** (`P=0.852, R=0.810, mAP50=0.853`), overall `mAP50 = 0.888` (`74.0 ms/img` CPU — **2x faster**).

`setup_models.py` downloads the pinned upstream person, hairnet/gloves, and apron checkpoints (about 146 MB when `models/kitchen_sop_mask.pt` is present), verifies SHA-256, and skips downloading the weaker fallback face-mask weights when `models/kitchen_sop_mask.pt` is installed. `PPE_MODEL_PATH` can point to your own checkpoint, and `PPE_AUX_MODELS` accepts a semicolon-separated path list or `-` to disable auxiliaries. An unsupported required item is explicitly marked **Not checked**.

## Verification and limits

- `python -m pytest -q` tests compliance logic with simulated boxes in an isolated database.
- `python verify_demo.py` checks a fresh database, login, page rendering, camera setup, pause/resume,
  and real CPU inference with the downloaded weights. The sample image is a smoke test, not a PPE benchmark.
- No labeled, representative kitchen footage was used to measure end-to-end accuracy. The app infers absence
  from sustained misses as well as model detections of bare hands, uncovered hair or missing gear;
  occlusion and out-of-frame items can still cause false alerts. Review the evidence before acting.
  The gloves check can detect a visible glove but does not independently verify both hands are in view.
- To measure performance at a station, label clips with each item present, absent and occluded.
  Test individuals and groups, count false and missed alerts separately by item, and measure time to
  verdict before tuning thresholds. Leave `PPE_IMGSZ` at 640 initially; lowering it can reduce
  latency but may make small PPE harder to see.

## Training and packaging

To retrain the face-mask model from online labeled images + synthetic kitchen-lighting
augmentations with no API key required:

```powershell
python train_ppe_model.py --hf-face-mask --epochs 8 --imgsz 512 --batch 16 --output models/kitchen_sop_mask.pt
```

To train a custom multi-class model on your own labeled YOLO dataset, run
`python train_ppe_model.py --data path\to\data.yaml`, or use `colab_train_ppe_model.ipynb`
for faster GPU training. Keep training and validation footage separate from final evaluation clips.

`python make_submission.py` rebuilds `dist/Kitchen-SOP-Submission.zip` without the local SQLite
database, camera evidence, session key, training data or executable tools. See
`SYSTEM_ARCHITECTURE.md` and `DATABASE_SCHEMA.md` for implementation details.

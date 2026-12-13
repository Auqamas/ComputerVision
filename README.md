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

## Model sources

- Person: [Ultralytics YOLOv8n](https://github.com/ultralytics/assets/releases/tag/v8.3.0).
- Net cap and gloves: [KhawlaQuraan Hairnet/Gloves v3](https://huggingface.co/KhawlaQuraan/hairnet-gloves-yolov8-finetuned-v3).
- Apron: [Yasir-Bhatti Apron Detector](https://huggingface.co/Yasir-Bhatti/apron-detector).
- Face mask: [SafetyVision v2](https://huggingface.co/ayushgupta7777/safetyvision-yolov8).

`setup_models.py` downloads pinned versions, verifies SHA-256, and preserves any different local
checkpoint instead of replacing it. The source ZIP does not redistribute checkpoints; two of
the upstream repositories do not specify a license on their model pages. The app runs these
specialists together; it does not claim to have trained a unified four-class model. `PPE_MODEL_PATH`
can point to your own checkpoint, and `PPE_AUX_MODELS` accepts a semicolon-separated path list or `-`
to disable auxiliaries. An unsupported required item is explicitly marked **Not checked**.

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

To train your own model, use a labeled YOLO-format dataset with
`python train_ppe_model.py --data path\to\data.yaml`, or use the included Colab notebook.
Keep the training and validation footage separate from the clips used for final evaluation.

`python make_submission.py` rebuilds `dist/Kitchen-SOP-Submission.zip` without the local SQLite
database, camera evidence, session key, training data or executable tools. See
`SYSTEM_ARCHITECTURE.md` and `DATABASE_SCHEMA.md` for implementation details.

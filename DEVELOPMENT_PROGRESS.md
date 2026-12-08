# DEVELOPMENT PROGRESS — Kitchen SOP Compliance Monitoring System

## Phase 1 — Audit (complete)

**Deliverable:** `PROJECT_AUDIT.md`

### Summary
- Inspected monolithic `app.py`, all templates, CSS/JS, SQLite, YOLO weights.
- Confirmed PPE model classes: **Glove**, **Hairnet** only.
- Documented architecture, gaps, security, CV limits, DB, performance.

### Files created
- `PROJECT_AUDIT.md`

### Tests
- Manual inspection (models, schema, routes, data counts).

---

## Phase 2 — Errors, cameras, database (complete)

### Changes
1. **DB migrations** via `schema_version` + additive columns (`is_active`, camera health, alert `violation_type`/`status`/`severity`/`chef_label`).
2. **Credential hygiene:** redacted `stream_url` in API/UI; discover cache keeps passwords server-side (`discover_id` only in browser).
3. **FrameHub health:** ONLINE / OFFLINE / CONNECTING / ERROR / PAUSED; persisted to camera rows.
4. **Alert dedupe** by camera + violation type with cooldown; honest Net Cap / gloves wording.
5. **Auth:** deactivate/activate users; inactive sessions cleared; `FLASK_SECRET_KEY` env support; `.env.example`.
6. **UI honesty:** dashboard states only Net Cap + Gloves as currently supported.

### Files modified / created
- `app.py`, `static/js/app.js`, `static/css/app.css`
- `templates/dashboard.html`, `templates/camera.html`, `templates/account.html`
- `.env.example`, `DEVELOPMENT_PROGRESS.md`

### Tests executed
- `python -m py_compile app.py` → OK
- Schema smoke: `is_active`, `health_status`, `violation_type` present; existing counts preserved (1 user, 1 camera, 111 alerts).
- HTTP login + dashboard + `/api/alerts` → 200.

---

## Phase 3 — Person tracking, PPE association, overlays (complete)

### Changes
1. **Headwear mapping honesty:** only `Hairnet` → **Net Cap**; unsupported labels return `None` (no fake Chef Cap detection).
2. **Association:** IoU + normalized center distance (ByteTrack-style matching without sharing YOLO track state across cameras).
3. **Compliance states:** `UNKNOWN` / `PENDING` / `COMPLIANT` / `VIOLATION` with confirmation + recovery streaks.
4. **Alerts:** only fire on `VIOLATION` (not PENDING flicker).
5. **Overlays:** Chef ID, Net Cap/Gloves YES/NO, status color (green/red/yellow/gray), confidence when available; label anti-overlap.
6. **Track lifetime:** longer miss tolerance for confirmed chefs (`TRACK_MISS_CONFIRMED`).

### Files modified / created
- `app.py`
- `tests/test_compliance.py`
- `requirements.txt` (+ pytest, requests, numpy)

### Tests executed
- Simulated unit checks (no camera hardware):
  - `classify_headwear` honesty
  - compliance transitions
  - two-chef independent IDs/PPE (`Chef 1 COMPLIANT`, `Chef 2 VIOLATION`)
  - stream URL redaction
  - migrated schema columns
- `pytest tests/test_compliance.py` (after installing pytest)

### Remaining after Phase 3
- Phase 4: richer incident workflow + evidence snapshots.
- Phase 5: SaaS navy/cyan dashboard redesign + live monitoring page.
- Phase 6: analytics, PDF/CSV, SOP rule admin UI.
- Phase 7: CSRF, encrypted camera passwords, performance polish.
- Phase 8–9: broader tests + full documentation suite.

---

## Phase 4 — Compliance incidents + evidence (complete)

### Changes
- Alert columns: `evidence_path`, `confidence`, `resolved_at`, `resolved_by`, `notes` (schema v3).
- Annotated JPEG snapshots on confirmed violations under `evidence/YYYY-MM-DD/camera_<id>/`.
- `/breaches` desk: search, filters, acknowledge/resolve (history preserved), CSV export.
- Auth-gated `/files/evidence/...` snapshot serving.
- Evidence retention prune (`MAX_EVIDENCE_FILES`).

### Tests executed
- `pytest tests/test_compliance.py` → **6 passed**
- HTTP: `/breaches` 200, `/breaches/export.csv` 200, schema max version ≥ 3

---

## Phase 5 — Dashboard redesign (in progress)

### Changes so far
- Light SaaS theme: white paper, navy text, cyan accents (Manrope/Sora).
- Dashboard stats from DB/live health: total/online/offline cameras, active violations, breaches today, compliance %.
- Station overview chips from real camera locations.
- Health badges on live cards; breach desk link in nav + dashboard.

### Remaining Phase 5
- Dedicated multi-camera monitoring layout polish
- Full-screen camera viewing controls

---

## Phase 4 — Compliance incidents + evidence (complete)

### Changes
- Alert columns: `evidence_path`, `confidence`, `resolved_at`, `resolved_by`, `notes` (schema v3).
- Annotated JPEG snapshots on confirmed violations under `evidence/YYYY-MM-DD/camera_<id>/`.
- `/breaches` desk: search, filters, acknowledge/resolve (history preserved), CSV export.
- Auth-gated `/files/evidence/...` snapshot serving.
- Evidence retention prune (`MAX_EVIDENCE_FILES`).

### Tests executed
- `pytest tests/test_compliance.py` → **6 passed**
- HTTP: `/breaches` 200, `/breaches/export.csv` 200, schema max version ≥ 3

---

## Phase 5 — Dashboard redesign (complete)

### Changes
- Light SaaS theme: white paper, navy text, cyan accents (Manrope/Sora).
- Dashboard stats from DB/live health: total/online/offline cameras, active violations, breaches today, compliance %.
- Station overview chips from real camera locations.
- Camera detail: health, pause/resume detection, enable/disable, fullscreen.
- Health badges on live cards; breach desk link in nav + dashboard.

### Tests executed
- Dashboard HTML contains Total cameras / Kitchen stations / Compliance.
- Camera detail exposes Pause detection + Full screen.

---

## Phase 6 — Analytics + SOP rules (complete enough for demo)

### Changes
- `/analytics` — daily breaches, compliance proxy series, by type/station/camera, peak hours (all from SQLite).
- `/sop-rules` (admin) — require Net Cap/gloves; apron/mask policy-only NOT CONFIGURED; confirmation/recovery/confidence thresholds.
- `sop_rules` table (schema v4); thresholds applied on boot and after save.
- README.md / DATABASE_SCHEMA.md / TESTING_REPORT.md added.

### Remaining later
- Dedicated PDF library report (CSV export ships; browser print is available).
- Per-station SOP rule rows in UI (schema supports `station`).

---

## Phase 7 — Security / lifecycle (partial complete)

### Changes
- Built-in CSRF tokens on all POST forms + JS fetch headers (no Flask-WTF required; PyPI install timed out).
- `SESSION_COOKIE_SECURE` via env when serving HTTPS.
- FrameHub shutdown cleanup via `atexit` / `finally`.

### Tests executed
- Login without CSRF blocked; login with CSRF succeeds.
- `pytest tests/test_compliance.py` → **6 passed**
- `/analytics` 200 after authenticated CSRF login.

### Still open
- Encrypt camera passwords at rest
- Broader pytest coverage for RBAC routes
- Native PDF report package

---

## Phase 8 — Four-item SOP pipeline + training script (app side complete, model NOT trained yet)

Date: 2026-12-04

### Findings
- `noheadcapmissingdataset.pt` is an unfinished checkpoint: 2 of 25 requested epochs, stored validation
  mAP50 ≈ 0.05. Classes: Glove, Hairnet. This explains weak / unstable PPE detection.
- No dataset on this machine; the original (`Kitchen-PPE-BBOX` v3, 370 images) has no apron or mask class.
- Machine has no CUDA GPU (`torch 2.7.0+cpu`, Intel Iris Xe). Measured 5.9 s per batch of 16 at 640 px
  on a 96-image synthetic set, i.e. roughly 4 hours per epoch on a 42k-image dataset.
- Candidate dataset: Roboflow Universe `sahanaworkspace/kitchen_ppe-zwcwd` v1 — classes mask, apron,
  gloves, hairnet; 41,937 train / 3,664 val / 614 test images. Download needs a Roboflow API key
  (unauthenticated request returns HTTP 401). Its licence was not visible on the pages read.

### Changes
- `ppe_registry.py` — single definition of the four SOP items (Net Cap, Gloves, Apron, Face Mask) and
  the model-class-name mapping. Absence classes (`no_mask`, `incorrect_mask`, …) never count as PPE.
- `app.py`
  - PPE weights: `PPE_MODEL_PATH` env → `models/kitchen_sop_ppe.pt` if present → legacy weights.
  - Capabilities are read from the loaded model's class list (`ppe_capabilities()`), no static table.
  - An item is enforced only when required in SOP rules AND detectable (`active_ppe_items()`).
    The `require_*` switches now really drive enforcement (previously stored but ignored).
  - `raw_detect` returns detections per item; apron (torso) and mask (head) association added.
  - `LineTracker` / `compliance_status` generalised to any number of items; nothing enforceable → UNKNOWN.
  - Alerts: `missing_apron`, `missing_face_mask` added alongside `missing_net_cap`, `missing_gloves`.
  - Schema v6: one-time `require_apron = 1`, `require_face_mask = 1` on the global rule row.
- Templates: dashboard strip, camera legend, SOP rules cards and analytics chips are generated from the
  registry and show checked live / detectable, not required / not configured.
- `train_ppe_model.py` — downloads (Roboflow API, ZIP, or existing `data.yaml`), checks classes, trains
  from `yolov8n.pt`, validates, and installs `models/kitchen_sop_ppe.pt` + `.json` report only if
  validation mAP50 ≥ `--min-map50` (default 0.5). Existing weights are renamed, never overwritten.
  `--resume` continues an interrupted run and can re-fetch the dataset first.
- `colab_train_ppe_model.ipynb` — chosen training route (free Colab T4 GPU). Self-contained: embeds
  exact copies of `ppe_registry.py` and `train_ppe_model.py`, asks for the Roboflow key with a hidden
  prompt, keeps checkpoints in Google Drive, auto-resumes after a disconnect, downloads the weights + report.
- Decision (user): keep the standing-person chef filter unchanged. A person sitting close to the camera
  (box height/width below 1.35) is not tracked as a chef, so no PPE check runs on them.

### Tests executed
- `python -m pytest tests -q` → **17 passed** (simulated boxes; includes 4-class and 2-class model class lists).
- Training script end to end on a **synthetic** 96-image dataset written to a temp folder (1 epoch, CPU):
  ran, validated, wrote report, installed to a temp path. Quality gate refused a 0.006 mAP50 run (exit 2).
  This proves the script works here; it says nothing about PPE accuracy.
- Resume: a 4-epoch synthetic run was killed after epoch 1, then `--resume --data …` continued from
  epoch 2 to 4, validated and installed (temp path).
- Notebook: valid JSON, embedded scripts identical to the project files, all code cells compile.
  **It has not been executed in Colab.**
- App loaded the synthetic 4-class weights via `PPE_MODEL_PATH`: all four items became active.
- HTTP smoke test with the real (legacy) weights: dashboard, SOP rules save/restore, CSRF rejection,
  breaches filters for all four types, analytics, CSV export, 93 MJPEG frames from the webcam stream
  with no detection errors.

### Not done / not validated
- **No real 4-class model has been trained.** Apron and Face Mask show as not configured until
  `train_ppe_model.py` is run on a real dataset.
- Detection accuracy on real kitchen video is unmeasured for every item.
- Roboflow download path of the training script is untested (no API key on this machine).
- The Colab notebook has not been run on Colab (Drive mount, GPU training, file download are unexercised).

---

## Phase 9 — Accuracy, shared detection engine, live detection strip (complete, 2026-12-08)

### Model comparison (measured on this CPU, i5-1135G7, 480×640 webcam frames)

| Weights | Size | Classes | Stored val mAP50 | Speed @640 | Speed @480 |
|---------|------|---------|------------------|------------|------------|
| `yolov8n.pt` (person + kitchen objects) | 3.2M params | COCO 80 | – | 59 ms | 42 ms |
| `noheadcapmissingdataset.pt` (legacy, 2 epochs) | 11M | Glove, Hairnet | **0.051** | 56 ms | – |
| `models/kitchen_sop_ppe.pt` = KhawlaQuraan hairnet-gloves v3 (YOLOv8l) | 43.6M | Bare Hand, Hairnet, Glove, Bare Hair | **0.973** (P 0.935, R 0.929) | 520 ms | 341 ms |
| `models/hf_safetyvision_v2_best.pt` (YOLOv8s, not enabled) | 11.1M | 13 incl. Gloves, Mask, NO-Gloves, NO-Mask | 0.787 (mask precision ≈ 0.39) | 138 ms | – |

**Decision:** the Khawla YOLOv8l weights are the most accurate option available for Gloves + Net Cap and
are what `models/kitchen_sop_ppe.pt` now contains. They are ~9× slower than the legacy weights, so
inference was moved out of the MJPEG generator (below). Apron and Face Mask still need the 4-class
model from `colab_train_ppe_model.ipynb` — no weights for those exist on this machine. The stored mAP50
values come from the authors' validation sets; **accuracy on real kitchen video is still unmeasured.**

### Changes
- **Gloves** (user report: blue/white gloves showed NO): legacy weights produced zero glove boxes even at
  conf 0.10 → replaced with the Khawla weights; glove scoring widened to the lower body region with a
  small-box bonus; `GLOVE_CONF` 0.35; close-up upper-body chefs (seated at a desk) are accepted via
  `looks_like_hand_not_chef(close_up=…)` — this relaxes the earlier "standing chef only" filter.
- **Sticky PPE per chef**: once an item is seen on a confirmed chef it is saved (`ppe_locked`), the chef
  is kept for `TRACK_MISS_CONFIRMED=160` frames when hidden, and every `PPE_RECHECK_SECONDS=3.0` s the
  system re-verifies over `PPE_RECHECK_FRAMES=5` frames. A saved YES is cleared early when misses
  reach `VIOLATION_STREAK` during the hold (fixes "still says gloves while bare-handed").
- **Negative evidence**: `ppe_registry.absence_item_for_class` / `map_absence_classes` map `Bare Hand`,
  `Bare Hair`, `no_mask`, `NO-Apron` … to the item they negate. `raw_detect` returns them as
  `negatives`; the tracker counts a bare box as a double miss and ignores a positive box on the same
  frame, and the recheck only re-confirms when hits exceed bare sightings. Drawn as thin red `No <Item>`
  boxes.
- **Kitchen objects**: `yolov8n` now also returns COCO kitchen classes (`KITCHEN_OBJECTS`: knife, bowl,
  bottle, cup, fork, spoon, cell phone, oven, microwave, sink, refrigerator, dining table) at
  `OBJECT_CONF=0.35`; drawn in grey and counted in the live strip.
- **Shared `DetectionEngine`** (one background thread per camera, refcounted by viewers, idle timeout
  `ENGINE_IDLE_SECONDS=20`): owns the `FrameHub`, tracker and alert logging; `generate_frames` only
  draws the latest `engine.snapshot()` on fresh frames, so the video stays smooth while the big model
  runs at ~1.3 checks/s. Footer shows `detector N ms, F checks/s`. `PPE_IMGSZ` env (default 640;
  480 is ~35 % faster) controls PPE inference size. `shutdown_engines()` on exit.
- **Readable overlay**: `draw_overlay` scales fonts/line widths with frame width, alpha-blended banner,
  label plates and footer strip.
- **Live strip** `GET /api/cameras/<id>/live` (login + access checked; `{"available": false, "reason"}`
  when off/starting) → `build_live_summary`: chefs total/compliant/violation/pending, per-item
  worn/missing/bare/detected with icon, kitchen object counts, per-chef rows, detector latency/fps/model.
  `static/js/app.js` polls it every 1 s and renders **Icon: (Number)** chips under the stage on
  `cameras/<id>` (full, with per-chef rows and recheck countdown), and compact chips on `/monitor` and the
  dashboard preview cards. CSS in `static/css/app.css` (`.live-strip`, `.live-chip`, `.live-people`).

### Tests executed
- `python -m pytest tests -q` → **26 passed** (new: absence mapping, Bare Hand blocks a stray Glove box,
  Bare Hand clears a saved YES in `VIOLATION_STREAK/2 + 1` frames, `build_live_summary` counts, live API
  rejects anonymous requests). Existing sticky/recheck/overlay tests unchanged and passing.
- HTTP smoke test on the running app (built-in webcam, Khawla weights): login → `/api/cameras/1/live`
  reports `Analyser starting` until the first cycle, then the full summary (`ppe_model`
  `kitchen_sop_ppe.pt`, `ppe_imgsz` 640); the MJPEG stream delivered 15 frames in 1.7 s while the
  detector ran at 690–825 ms per cycle (first cycle 2.9 s warm-up); a seated person was tracked as a
  chef with a Net Cap/Gloves violation and `Bare Hair` counted as negative evidence; `/cameras/1`,
  `/monitor`, `/` all render the strip markup; no `Detection failed` in the server log.

### Not done / not validated
- Apron and Face Mask remain **not configured** until the Colab 4-class model is trained (not run here).
- The copies of `ppe_registry.py` / `train_ppe_model.py` embedded in `colab_train_ppe_model.ipynb`
  predate the icon/absence-alias additions; regenerate the notebook before training.
- Detection accuracy on real kitchen video is unmeasured; the table above reports the authors' stored
  validation metrics and this machine's speed only.
- Frame-count thresholds (`VIOLATION_STREAK=6`, `CHEF_CONFIRM_FRAMES=4`, `PPE_RECHECK_FRAMES=5`) are
  now engine cycles (~1.3/s), so a new violation takes ≈4–5 s to be flagged.

---

## Phase 10 — Full 4-item Kitchen SOP coverage via multi-model ensemble (2026-12-08)

The fourth required SOP item is **Face Mask**. No single local `.pt` covered Gloves + Hairnet +
Apron + Face Mask, so the detector now runs a primary file plus automatic auxiliaries:

| Item | Weight file | Source |
|------|-------------|--------|
| Gloves, Net Cap (+ Bare Hand / Bare Hair) | `models/kitchen_sop_ppe.pt` | KhawlaQuraan hairnet-gloves v3 |
| Apron (+ `no_apron`) | `models/hf_apron_best.pt` | Yasir-Bhatti/apron-detector (HF) |
| Face Mask (+ `NO-Mask`) | `models/hf_safetyvision_v2_best.pt` | SafetyVision v2 |

`resolve_ppe_aux_paths` loads the apron/mask files only when the primary weights lack those
classes. `PPE_AUX_MODELS` can override (`path1;path2`) or disable (`-`). `raw_detect` merges and
NMS's boxes; capabilities / SOP page / live strip all show every item as **Checked live**.

### Tests executed
- `python -m pytest tests -q` → **27 passed** (includes multi-model union covering all four items).
- Restart smoke: startup log lists all four items; `/sop-rules` badges "Checked live" for Net Cap,
  Gloves, Apron, Face Mask; `/api/cameras/1/live` reports
  `ppe_models: [kitchen_sop_ppe.pt, hf_apron_best.pt, hf_safetyvision_v2_best.pt]` and
  `ppe_items` for all four. Cycle latency ≈ 1.9 s on this CPU (three YOLO passes). Accuracy on
  real kitchen video is still unmeasured; SafetyVision mask precision is known to be weaker than
  the Khawla glove/hairnet figures.

### Not a single 4-class train
A unified model from `colab_train_ppe_model.ipynb` / `train_ppe_model.py` on the Roboflow
`kitchen_ppe` dataset would replace the auxiliaries. That has not been run here (no Roboflow key).

---

## Phase 11 — Wearables-only output (2026-12-08)

- Visible/detectable SOP categories are restricted to **Gloves, Net Cap (Hairnet), Apron, Face Mask**.
- `yolov8n.pt` runs only its Person class; knife, cup, phone, bowl and all other COCO object inference
  was removed.
- Each PPE model receives an explicit class-ID allowlist. SafetyVision can return only Gloves, Mask,
  NO-Gloves and NO-Mask; Goggles, Hardhat, Safety Vest, Person and its other classes are excluded at
  inference.
- Bare Hand, Bare Hair, no_apron and NO-Mask remain internal negative evidence for avoiding false
  compliance, but their boxes are not drawn and they are not listed as wearable detections.
- Live API keeps `objects: []` for old frontend compatibility; the UI no longer renders object chips.
- `python -m pytest tests -q` → **27 passed**, including assertions that unwanted SafetyVision
  classes are excluded and supplied legacy object boxes are ignored.

---

## Phase 12 — Ghost-free tracking, display delay, private chef sessions (2026-12-08)

User report (phone camera, empty room): three stale "Chef N VIOLATION" boxes stayed on screen and
labels showed `??`.

- **Cause:** confirmed tracks were kept and drawn for `TRACK_MISS_CONFIRMED=160` engine cycles
  (minutes at 0.6 checks/s) even when not seen; `·` cannot be rendered by OpenCV Hershey fonts.
- **Time-based lifetime:** a chef is drawn only if seen within `TRACK_SHOW_SECONDS=2.0`; hidden chefs
  are remembered for `TRACK_KEEP_SECONDS=6.0` (same ID on return), then their session is closed.
  Unconfirmed boxes are dropped after `TRACK_MISS_UNCONFIRMED=2` missed cycles.
- **Display delay:** a confirmed chef shows `Chef N - checking...` (grey) until the first full PPE
  check settles (`ppe_locked`); no YES/NO or alerts before that.
- **Viewer cleanup:** "Next check", "Person %" and detector-timing footer removed from the video;
  recheck countdown and model/latency line removed from the live strip. `/api/cameras/<id>/live`
  returns detector internals only to admins.
- **Private per-chef records:** every track has a `uid`; schema **v7** adds `chef_sessions`
  (camera, first/last seen, duration, cycles, last/worst status, violation cycles, per-item yes/no
  counts as JSON, ended flag). Written every `SESSION_SAVE_SECONDS=5` while visible and closed when
  the chef leaves, the source changes or the engine stops. Not shown in any page.

### Tests executed
- `python -m pytest tests -q` → **32 passed** (new: empty room clears boxes, noise box dropped,
  checking state before first verdict, ASCII overlay without internal lines, session upsert/close,
  schema v7).
- Live server restarted (schema migrated to 7, no errors). The phone stream was in CONNECTING
  state (phone app not serving), so live behaviour on the phone was **not** re-verified.

---

## Current runtime
- App: `http://127.0.0.1:5000`
- Default login (change after first sign-in): `admin` / `Admin@1234`
- PPE ensemble: Khawla gloves/hairnet + apron detector + SafetyVision mask — **all four SOP items
  enforced** when required in SOP rules.
- Chef/person detection only: `yolov8n.pt` restricted to Person.
- CPU only; detector ≈ 1.9 s per cycle at 640 px with three PPE models.

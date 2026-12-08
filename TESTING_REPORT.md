# TESTING REPORT — Kitchen SOP Compliance Monitoring System

**Date:** 2026-12-04  
**Environment:** Windows (build 10.0.22631), Python 3.12.6, torch 2.7.0+cpu (no CUDA GPU), ultralytics 8.3.147, Flask (debug off)

## Automated tests (executed)

```powershell
python -m pytest tests -q
```

Result: **17 passed**

| Test | Type | Result |
|------|------|--------|
| `test_class_names_map_to_sop_items` | Class-name mapping | PASS |
| `test_absence_and_unrelated_classes_are_never_ppe` | `no_mask` etc. never count as PPE | PASS |
| `test_classify_headwear_only_hairnet` | Class-name mapping | PASS |
| `test_capabilities_follow_the_loaded_model` | 2-class vs 4-class vs no model (fake class lists) | PASS |
| `test_sop_rule_switch_disables_enforcement` | SOP rule switches | PASS |
| `test_compliance_status_transitions` | Simulated state machine | PASS |
| `test_tracker_assigns_independent_chef_ids` | Simulated multi-chef tracking | PASS |
| `test_four_item_model_checks_every_item` | Simulated boxes, 4 items | PASS |
| `test_ppe_is_not_shared_between_chefs` | Simulated boxes, 2 adjacent chefs | PASS |
| `test_unsupported_item_is_never_reported_missing` | 2-class weights never raise apron/mask alerts | PASS |
| `test_no_enforceable_items_is_unknown_not_compliant` | No model → UNKNOWN | PASS |
| `test_violation_then_recovery` | Simulated state machine | PASS |
| `test_overlay_draws_for_four_items` | Overlay rendering | PASS |
| `test_violation_type_inferred_from_issue_text` | Backfill helper | PASS |
| `test_redact_stream_url` | Security helper | PASS |
| `test_schema_migrated` | Live SQLite schema (v6) | PASS |
| `test_evidence_snapshot_roundtrip` | Simulated filesystem | PASS |

These tests use hand-made boxes and fake class lists. They check the tracking and compliance logic,
**not** how accurately any weights detect PPE on real video.

## Training script (executed, synthetic data only)

| Check | Result |
|-------|--------|
| `train_ppe_model.py --data <synthetic 96/24 images, 4 classes>` 1 epoch, 640 px, CPU | Ran, validated, wrote report, installed weights to a temp path |
| Default quality gate (`--min-map50 0.5`) on a 0.006 mAP50 run | Refused to install, exit code 2 |
| App with `PPE_MODEL_PATH` → synthetic 4-class weights | Net Cap, Gloves, Apron, Face Mask all active |
| Interrupted run (killed after epoch 1 of 4) then `--resume --data …` | Continued from epoch 2 to 4, validated, installed (temp path) |
| `--resume` with no run to continue | Clear error, exit 1 |
| `colab_train_ppe_model.ipynb` static check | Valid JSON; embedded scripts identical to the project files; code cells compile |
| Measured CPU speed | 5.9 s per batch of 16 at 640 px (6 batches, synthetic images) |
| `yolov8n.pt`, `noheadcapmissingdataset.pt` after the runs | Unmodified (`git status`) |

The synthetic dataset is coloured rectangles. It proves the script runs on this machine; the resulting
weights were discarded and are not a PPE model.

## HTTP smoke tests (executed, real legacy weights)

| Check | Result |
|-------|--------|
| `POST /login` with CSRF (admin) | 302 → dashboard |
| `GET /` | 200; Net Cap + Gloves "checked live", Apron + Face Mask "not configured" |
| `GET /sop-rules` | 200; cards match the loaded weights (`Glove`, `Hairnet`) |
| `POST /sop-rules` gloves off, then restore | DB flags `(1,0,1,1)` then `(1,1,1,1)`; card switched to "Detectable · not required" |
| `POST /sop-rules` without CSRF (trying to switch 3 items off) | 302, DB flags unchanged `(1,1,1,1)` |
| `GET /breaches` + each of the 4 type filters + invalid type | 200 |
| `GET /breaches/export.csv` | 200, 117 incidents |
| `GET /analytics`, `GET /monitor`, `GET /cameras/1` | 200 |
| `GET /cameras/1/stream` (built-in webcam, 12 s) | 93 frames, no detection errors in the server log |
| Schema version | **6**; 117 alerts and 1 camera retained |

## 2026-12-08 — Khawla weights, shared engine, live strip (executed)

Automated: `python -m pytest tests -q` → **26 passed** (17 above plus sticky-hold, false-glove clearing,
3 s recheck, chef-ID survival, absence mapping, Bare Hand vs stray Glove box, Bare Hand fast clear,
`build_live_summary` counts, live API anonymous rejection). Still simulated boxes.

Model benchmarks on this machine (CPU, 480×640 frames, 10 runs after warm-up):

| Weights | Stored val mAP50 | @640 | @480 |
|---------|------------------|------|------|
| `yolov8n.pt` | – | 59 ms | 42 ms |
| `noheadcapmissingdataset.pt` | 0.051 | 56 ms | – |
| `models/kitchen_sop_ppe.pt` (Khawla YOLOv8l) | 0.973 | 520 ms | 341 ms |
| `models/hf_safetyvision_v2_best.pt` (not enabled) | 0.787 | 138 ms | – |

Live HTTP smoke test (built-in webcam, Khawla weights):

| Check | Result |
|-------|--------|
| `GET /api/cameras/1/live` before the first cycle | `{"available": false, "reason": "Analyser starting"}` |
| `GET /cameras/1/stream` | 15 frames in 1.7 s while the detector ran |
| `GET /api/cameras/1/live` after start | full summary: `ppe_model` `kitchen_sop_ppe.pt`, latency 690–825 ms/cycle (first 2.9 s), 1.2–1.4 checks/s, 1 chef → VIOLATION (Net Cap + Gloves), `Bare Hair` counted under `net_cap.bare` |
| `GET /cameras/1`, `/monitor`, `/` | 200, each contains the `data-live-camera` strip |
| Server log | no `Detection failed` / tracebacks |
| Anonymous `GET /api/cameras/1/live` (test client) | redirected to login |

## 2026-12-08 — Four-item ensemble (executed)

| Check | Result |
|-------|--------|
| `pytest` | **27 passed** (multi-model union test included) |
| Startup coverage log | Net Cap, Gloves, Apron, Face Mask all mapped |
| `/sop-rules` | All four cards show "Checked live" |
| `/api/cameras/1/live` | `ppe_items` has apron+face_mask+gloves+net_cap; 3 weight files listed; ~1.9 s/cycle |

Auxiliaries downloaded from Hugging Face (`Yasir-Bhatti/apron-detector`, SafetyVision v2 already on disk).
This is an ensemble, not one trained 4-class Kitchen SOP model.

## Not validated

- **No unified 4-class Kitchen SOP model has been trained** on the Roboflow kitchen PPE dataset.
- Accuracy of apron / face-mask auxiliaries on real kitchen video (author metrics only).
- Accuracy of the installed Khawla weights on real kitchen video (0.973 mAP50 is the author's validation
  figure); the legacy weights' stored mAP50 is ≈ 0.05.
- The glove/hairnet behaviour was checked by hand on one webcam at a desk, not in a kitchen.
- Roboflow download path of `train_ppe_model.py` (no API key on this machine).
- `colab_train_ppe_model.ipynb` has not been executed on Colab (Drive mount, GPU training, download cell).
- Live RTSP/NVR reconnect under failure.
- Full role matrix for every route.
- PDF report generation (not implemented; CSV only).

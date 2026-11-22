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

## Current runtime
- App: `http://127.0.0.1:5000`
- Default login (change after first sign-in): `admin` / `Admin@1234`
- PPE model supports: **Glove**, **Hairnet** (shown as Net Cap) only.

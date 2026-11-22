# PROJECT AUDIT — Kitchen SOP Compliance Monitoring System

**Audit date:** 2026-11-22  
**Workspace:** `D:\Xelpr\Computer Vision`  
**Phase:** 1 (inspection only; no destructive rewrite)  
**Stack observed:** Python 3.12, Flask 3.1.3, OpenCV 4.11.0, Ultralytics 8.3.147, SQLite

---

## 1. Existing project architecture

The application is a **monolithic Flask app** centered on `app.py` (~1,820 lines). There are **no separate Python packages/modules** for vision, cameras, auth, or database.

```
Browser (HTML/CSS/JS)
        |
     Flask routes (app.py)
        |
  +-----+------+------------------+
  |            |                  |
SQLite     FrameHub(s)      YOLO models
users /    OpenCV capture   yolov8n.pt (person)
cameras /  shared frames    noheadcapmissingdataset.pt (Glove, Hairnet)
alerts
```

**Request flow**

1. User signs in → session cookie stores `user_id`.
2. Dashboard lists cameras owned by that user (admins see all).
3. Live view hits `/cameras/<id>/stream`.
4. `generate_frames()` acquires a `FrameHub` for the camera source.
5. Frames are analyzed with person + PPE YOLO models under a global `infer_lock`.
6. Overlays are JPEG-encoded and streamed as `multipart/x-mixed-replace`.
7. Breaches are inserted into `alerts`.

**UI structure**

| Page | Route | Role |
|------|-------|------|
| Login | `/login` | Public |
| Live floor | `/` | Authenticated |
| Camera setup | `/cameras` | Authenticated |
| Camera detail | `/cameras/<id>` | Authenticated + ownership |
| Account | `/account` | Authenticated (user admin for people) |
| Alerts API | `/api/alerts` | Authenticated |
| Legacy `/settings` | redirects to cameras | — |

---

## 2. File-by-file overview

| Path | Size (approx.) | Purpose | Notes |
|------|----------------|---------|-------|
| `app.py` | 64 KB | Entire backend | Auth, DB, vision, streaming, discovery |
| `templates/base.html` | small | Layout shell, fonts, CSS/JS includes | OK |
| `templates/shell.html` | small | Sidebar + sign-out dialog | OK |
| `templates/login.html` | small | Sign-in | Shows default credentials when still active |
| `templates/dashboard.html` | small | Live floor + stats + alerts | Stats are limited |
| `templates/cameras.html` | medium | Camera CRUD + discovery | Combined setup UI |
| `templates/camera.html` | small | Single-camera detail | OK |
| `templates/account.html` | small | Password + people | No edit/deactivate user |
| `templates/alert_rows.html` | tiny | Alert table rows | OK |
| `templates/flashes.html` | tiny | Flash messages | OK |
| `static/css/app.css` | ~16 KB | Warm cream/tomato theme | Not SaaS navy/cyan yet |
| `static/js/app.js` | ~11 KB | Menu, dialog, discover, camera form | Discover posts password in form fields |
| `static/favicon.svg` | tiny | Icon | OK |
| `sop_database.db` | ~28 KB | SQLite data | 1 user, 1 camera, 111 alerts |
| `instance/secret.key` | 64 B | Flask secret | Local file; not env-based |
| `yolov8n.pt` | ~6.5 MB | Person model | COCO person class |
| `noheadcapmissingdataset.pt` | ~24 MB | PPE model | **Only** `{0: Glove, 1: Hairnet}` |
| `requirements.txt` | tiny | flask, opencv-python, ultralytics | No pinned versions; no pytest/CSRF libs |
| `Kitchen SOP.docx` | docs | User documentation | Present |
| `ngrok.exe` | ~33 MB | Tunnel binary | Should not ship in academic deliverable by default |
| `__pycache__/` | — | Bytecode | Ignore |

**Missing (expected by master prompt, not present today)**

- `README.md`, `DEVELOPMENT_PROGRESS.md`, `SYSTEM_ARCHITECTURE.md`, `DATABASE_SCHEMA.md`, `TESTING_REPORT.md`
- `.env` / `.env.example`
- `tests/`
- Separate analytics / incidents / SOP rules pages
- Evidence snapshot storage
- Migration system
- Modular Python packages

---

## 3. Existing features (working)

### Authentication / users
- Login + logout (POST) with hashed passwords (`werkzeug.security`).
- Session cookie: HTTP-only, SameSite=Lax, 12-hour lifetime.
- Roles: `admin`, `operator`.
- Admin can create/delete other users (delete blocked if cameras remain).
- Password change for current user.
- Login attempt throttling (in-memory).
- Default admin bootstrap if DB has no users (`admin` / `Admin@1234`).

### Cameras
- Per-user camera ownership; admin sees all.
- Connection types: webcam index, full stream URL, IP/NVR fields.
- Save / edit / delete / enable-disable toggle.
- Connection test endpoint.
- Local webcam scan.
- NVR/IP channel scan (common path patterns).
- Shared `FrameHub` so one OpenCV capture serves multiple viewers.
- Source preview masking for passwords in displayed URLs.

### Vision / streaming
- Dual-model pipeline: person (`yolov8n`) + PPE (`noheadcapmissingdataset`).
- Hairnet displayed as **Net Cap**.
- Extensible name mapping for future cap classes (not claimed as detected unless model supports them — mapping exists, UI still implies more caps than model has).
- Hand-sized false person rejection heuristics.
- IoU-based chef tracking (`LineTracker`) with confirmation frames.
- One-to-one PPE assignment to people.
- Temporal streak smoothing before COMPLIANT/VIOLATION style outcomes.
- Per-chef breach log text (e.g. `Chef 16: missing gloves`).
- Overlay banner + boxes + labels.

### UI
- Responsive sidebar layout.
- Live MJPEG tiles on dashboard.
- Sign-out confirmation dialog.
- Flash messages.

---

## 4. Broken, incomplete, or misleading features

| Item | Severity | Detail |
|------|----------|--------|
| Model vs UI mismatch | High | UI advertises Chef Cap, Bouffant, Skull Cap, Visor, etc. Loaded PPE model only has **Glove** and **Hairnet**. Master prompt forbids pretending unsupported classes are detected. |
| Chef ID instability | High | Custom IoU tracker reassigns IDs often (alerts show Chef 7, 14, 15, 16 in rapid succession). Not ByteTrack. |
| Duplicate / noisy breaches | High | 111 alerts for one camera; cooldown exists but new track IDs create new keys → repeated logs for same physical person. |
| Status vocabulary | Medium | No explicit COMPLIANT / VIOLATION / PENDING / UNKNOWN enums in API or DB; only overlay text + free-text issues. |
| Camera health states | Medium | No ONLINE/OFFLINE/CONNECTING/ERROR/PAUSED model; only enabled flag + placeholder frames. |
| Pause detection vs pause camera | Medium | Toggle disables camera entirely; no separate “pause detection, keep stream”. |
| NVR discovery blocking | Medium | Sequential `probe_source` can take a long time and may appear to freeze the request. |
| Live floor stats | Medium | Only total cameras / watching / today’s breaches — missing online/offline, detected chefs, compliance %, charts. |
| No dedicated Live Monitoring / Incidents / Analytics / SOP Rules pages | High (gap) | Required by master prompt; not built. |
| No evidence snapshots | High (gap) | Breaches are text-only. |
| No CSV/PDF export | High (gap) | Not present. |
| User edit / deactivate | Medium | Create + delete only; no activate/deactivate or edit. |
| Tests | High (gap) | No `tests/` directory. |
| README / architecture docs | Medium (gap) | Incomplete relative to master prompt (docx exists; markdown suite missing). |
| `ngrok.exe` in project | Low | Large binary; not part of core app logic. |

---

## 5. Security vulnerabilities

| Issue | Severity | Notes |
|-------|----------|-------|
| Default credentials in source | High | `DEFAULT_USERNAME` / `DEFAULT_PASSWORD` hardcoded; shown on login when still active. |
| No CSRF protection | High | State-changing POSTs have no CSRF tokens. |
| Camera passwords stored plaintext in SQLite | High | `cameras.password` is plain text. |
| Stream URLs may embed credentials | High | `public_camera` returns `stream_url` to the browser JSON (`#camera-data`). If URL contains `user:pass@`, credentials leak to the client. |
| Discover network returns password to UI | High | JS rebuilds hidden form fields including `password` from discover JSON. |
| Secret key as local file only | Medium | Not environment-driven; OK for local demo, weak for shared machines. |
| No HTTPS enforcement | Medium | Expected for local Flask demo; document for production. |
| Debug / threaded Flask server | Medium | `app.run(...)` development server; warning already printed. |
| In-memory login throttle | Low | Resets on process restart; not shared across workers. |
| SQL injection | Low (current) | Queries use parameterized `?` placeholders — good. |
| Access control | Mostly OK | `can_access` + login_required used on streams and camera mutations; keep verifying new endpoints. |

**Positive:** passwords hashed; session HTTP-only; camera passwords not included in `has_password`-style public fields (except via stream_url / discover path).

---

## 6. Computer vision limitations

### Models (verified)
- `noheadcapmissingdataset.pt` classes: `{0: 'Glove', 1: 'Hairnet'}`.
- `yolov8n.pt`: COCO; person class used.
- Ultralytics **8.3.147** includes `YOLO.track` → ByteTrack is available if integrated carefully.

### Current pipeline strengths
- Dual-model inference.
- Spatial association of PPE to persons.
- Hand false-positive filters.
- Confirmation frames before labeling a chef.
- Shared capture hub.

### Current pipeline weaknesses
1. **Not true multi-object tracking** — IoU matching only; IDs churn → academic/demo risk.
2. **Global `infer_lock`** — only one camera can run YOLO at a time; multi-camera FPS collapses.
3. **Inference inside stream generator thread** — couples viewing with heavy CPU work; blocking risk.
4. **Models loaded once (good)** but no shared detection worker / result bus per camera.
5. **Hairnet-only head cover** — cannot honestly claim Chef Cap detection.
6. **No confidence display** on chef nameplates (confidences exist internally for PPE items somewhat, not polished).
7. **No PENDING/UNKNOWN states** exposed cleanly.
8. **Partial bodies** — strict aspect/height filters reduce hand FPs but may miss distant/partial chefs.
9. **CPU-only** — no GPU assumed (correct for this environment).

---

## 7. Database issues

### Schema (current)
- `users` — OK basics; missing `is_active`, timestamps for updates.
- `cameras` — rich connection fields; **no FK** to users; password plaintext; no health columns.
- `alerts` — free-text `issue`; optional `camera_id`/`user_id`; **no FKs**, no chef_id column, no severity, no review status, no evidence path, no unique constraint for continuous violations.

### Observed data problems
- **111 alerts** for a single webcam session — indicates ID churn + insufficient dedupe.
- Timestamps are **local wall-clock strings**, not UTC.
- No indexes beyond primary keys.
- Foreign keys not enabled (`PRAGMA foreign_keys` not used in connection helper).
- No migration version table — schema evolved via ad-hoc `ALTER TABLE` in `init_db`.

### Records to preserve
- Existing users, cameras, alerts must **not** be wiped in later phases.
- Any schema changes need a **safe migration** path.

---

## 8. Performance problems

| Problem | Impact |
|---------|--------|
| Single global inference lock | Multi-camera demos become sequential/slow |
| YOLO every 2 frames per stream viewer | High CPU; scales poorly with open browser tabs |
| FrameHub copies every `latest()` frame | Memory/CPU overhead |
| NVR discover probes many paths synchronously | Long HTTP requests |
| Alert insert on every new track ID | DB write spam |
| Monolithic module import loads both YOLO models at startup | Slow cold start (acceptable if documented) |
| No process/thread shutdown registry | Hubs may linger until GC/daemon exit |

---

## 9. Frontend / UX gaps vs master prompt

- Theme is warm cream/tomato (kitchen brand), **not** the requested navy/cyan SaaS look.
- No analytics charts.
- No incident review workflow (NEW / ACKNOWLEDGED / RESOLVED).
- No full-screen / reconnect controls on camera cards.
- No compliance percentage or live chef counts from real detection state (detection state is not published to dashboard APIs).
- Camera setup is functional but dense; can be improved without removing features.

---

## 10. Recommended improvements (prioritized for later phases)

### Phase 2 — Stability (next)
1. Safe DB migrations: FKs (optional/enforced carefully), indexes, `schema_version`, preserve data.
2. Camera health fields + hub status (ONLINE/OFFLINE/CONNECTING/ERROR/PAUSED).
3. Harden FrameHub reconnect + discovery timeouts so Flask does not appear frozen.
4. Stop returning raw passwords / credentialed stream URLs to browser JSON.
5. Fix alert dedupe keys to use stable track identity + camera + violation type while continuous.

### Phase 3 — Vision
1. Integrate Ultralytics `model.track(..., tracker="bytetrack.yaml")` for persons if stable on this install.
2. Keep PPE association spatial + exclusive.
3. Explicit model capability registry: only Glove + Net Cap (Hairnet) marked **supported**.
4. COMPLIANT / VIOLATION / PENDING / UNKNOWN with configurable confirm/recover windows.
5. Professional overlays with color states + optional confidence.

### Phase 4 — Incidents
1. `incidents` table with chef_id, type, severity, status, evidence path.
2. Snapshot on confirmed violation.
3. Prevent duplicate open incidents.

### Phase 5–6 — UI + analytics + SOP rules
1. Redesign dashboard (navy/cyan SaaS) without removing camera/auth features.
2. Live monitoring, breaches, analytics pages with **real** data.
3. Admin SOP rule config gated by model capabilities.

### Phase 7 — Security + performance
1. CSRF, env-based secrets, encrypt or vault camera secrets.
2. Per-camera detection worker; shared results; rate-limited DB writes.

### Phase 8–9 — Tests + docs
1. `pytest` suite for auth, ownership, mapping, migrations.
2. Full markdown documentation set.

---

## 11. Compatibility constraints (must keep)

- Do **not** overwrite `yolov8n.pt` or `noheadcapmissingdataset.pt`.
- Do **not** delete `sop_database.db`.
- Keep existing routes working (`/`, `/login`, `/cameras`, `/account`, `/settings` redirect).
- Remain Windows-compatible.
- Ultralytics 8.3.x supports `.track` — preferred over inventing a weaker tracker if ByteTrack runs reliably here.
- PPE truth: **Glove**, **Hairnet → Net Cap** only, until a new weights file is provided.

---

## 12. Audit conclusion

The project is a **working Kitchen SOP demo**: login, multi-camera configuration, live streaming, person+PPE checks, and breach logging exist and are usable for a lab demo.

It is **not yet** university/commercial complete against the master prompt. The largest gaps are:

1. Honest PPE capability vs UI claims.  
2. Stable Chef IDs and breach deduplication.  
3. Modular architecture, incidents/evidence, analytics, SOP config.  
4. Security hardening (CSRF, credential exposure).  
5. Automated tests and full documentation suite.

**Phase 1 complete.** Next work should proceed to **Phase 2** with small, testable fixes (database safety, camera health/hub robustness, credential leakage, alert noise) without a destructive rewrite.

---

## Appendix A — Runtime inventory snapshot

- Users: 1 (`admin`)
- Cameras: 1 (`Built-in camera`, webcam 0, enabled)
- Alerts: 111 (mostly missing gloves / missing kitchen head cover with rising Chef IDs)
- Routes registered in `app.py`: ~19 primary + several legacy aliases
- Python modules: **1** (`app.py` only)

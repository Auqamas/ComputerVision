# TESTING REPORT — Kitchen SOP Compliance Monitoring System

**Date:** 2026-11-22  
**Environment:** Windows 10, Python 3.12, Flask (debug off), CPU YOLO inference

## Automated tests (executed)

Command:

```powershell
python -m pytest tests/test_compliance.py -q
```

Result: **6 passed**

| Test | Type | Result |
|------|------|--------|
| `test_classify_headwear_only_hairnet` | Simulated mapping | PASS |
| `test_compliance_status_transitions` | Simulated state machine | PASS |
| `test_tracker_assigns_independent_chef_ids` | Simulated multi-chef tracking | PASS |
| `test_redact_stream_url` | Security helper | PASS |
| `test_schema_migrated` | Live SQLite schema | PASS |
| `test_evidence_snapshot_roundtrip` | Simulated filesystem | PASS |

These are **not** live webcam/hardware validations. They do not prove GPU acceleration (CPU is used).

## Manual / HTTP smoke tests (executed)

| Check | Result |
|-------|--------|
| `POST /login` without CSRF | Blocked / returned to sign-in |
| `POST /login` with CSRF admin | 200 → dashboard |
| `GET /` dashboard stats + stations | 200, real counters |
| `GET /breaches` + CSV export | 200 |
| `GET /analytics` | 200 |
| `GET /sop-rules` (admin) | 200 |
| Schema version | **4** |
| Existing DB counts preserved after migrations | Yes (users/cameras/alerts retained) |

## Not yet covered by automated tests

- Live RTSP/NVR reconnect under failure
- CSRF tokens on forms
- Full role matrix for every route
- PDF report generation
- End-to-end webcam YOLO inference accuracy

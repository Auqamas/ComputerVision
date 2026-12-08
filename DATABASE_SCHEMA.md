# DATABASE SCHEMA — Kitchen SOP

SQLite file: `sop_database.db`  
Migrations: additive via `schema_version` (current target **7**)  
Foreign keys: `PRAGMA foreign_keys = ON`

## Tables

### users
| Column | Notes |
|--------|-------|
| id | PK |
| username | unique |
| password_hash | Werkzeug hash |
| display_name | |
| role | `admin` \| `operator` |
| created_at | local text timestamp |
| is_active | 1/0 (added v2) |

### cameras
| Column | Notes |
|--------|-------|
| id | PK |
| user_id | owner |
| name, location | station label |
| connection_type | webcam \| url \| ip |
| stream_url / protocol / host / port / username / password / stream_path / device_index | source fields |
| enabled | 1/0 |
| created_at | |
| health_status | ONLINE/OFFLINE/CONNECTING/ERROR/PAUSED/UNKNOWN |
| health_message, last_seen_at | |
| detection_paused | 1/0 |

### alerts (incidents)
| Column | Notes |
|--------|-------|
| id | PK / violation ID |
| timestamp, issue, camera | legacy + display |
| camera_id, user_id | ownership |
| chef_label | e.g. `Chef 2` |
| violation_type | `missing_net_cap` \| `missing_gloves` \| `missing_apron` \| `missing_face_mask` (v5 backfilled old rows) |
| status | NEW / ACKNOWLEDGED / RESOLVED |
| severity | |
| evidence_path | relative under `evidence/` |
| confidence | |
| resolved_at, resolved_by, notes | resolve never deletes row |

### sop_rules
| Column | Notes |
|--------|-------|
| id | PK |
| station | NULL = global |
| require_net_cap / require_gloves / require_apron / require_face_mask | 1/0. An item is enforced only when its flag is 1 AND the loaded PPE weights have a class for it. v6 set apron and face mask to 1 once. |
| violation_confirm_frames / recovery_frames | temporal smoothing |
| min_person_conf / min_ppe_conf | |
| updated_at | |

### chef_sessions (v7, internal — not shown in the UI)
One row per tracked chef visit on a camera.

| Column | Notes |
|--------|-------|
| id | PK |
| track_uid | UNIQUE random id of the tracker session |
| camera_id / user_id | camera and its owner |
| chef_label | `Chef N` as shown on the overlay at the time |
| first_seen / last_seen | local timestamps |
| duration_s | seconds between first and last sighting |
| cycles | detector cycles the chef was seen in |
| last_status / worst_status | COMPLIANT / PENDING / VIOLATION / UNKNOWN |
| violation_cycles | cycles spent in VIOLATION |
| items_json | `{"gloves": {"yes": n, "no": n}, ...}` per SOP item |
| ended | 0 while the chef is in view, 1 once they left / camera stopped |
| updated_at | last write |

### schema_version
Tracks applied migration version integers.

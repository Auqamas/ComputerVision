# DATABASE SCHEMA — Kitchen SOP

SQLite file: `sop_database.db`  
Migrations: additive via `schema_version` (current target **4**)  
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
| chef_label, violation_type | |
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
| require_net_cap / require_gloves | enforced when model supports |
| require_apron / require_face_mask | policy flags; detection NOT CONFIGURED |
| violation_confirm_frames / recovery_frames | temporal smoothing |
| min_person_conf / min_ppe_conf | |
| updated_at | |

### schema_version
Tracks applied migration version integers.

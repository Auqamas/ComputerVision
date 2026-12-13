import atexit
import csv
import io
import json
import math
import os
import re
import secrets
import sqlite3
import threading
import uuid
import time
from datetime import datetime, timedelta, timezone
from functools import wraps
from pathlib import Path
from urllib.parse import quote

os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp|stimeout;5000000|max_delay;500000",
)

import cv2
import numpy as np
from flask import (
    Flask,
    Response,
    abort,
    flash,
    g,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)
from ultralytics import YOLO
from werkzeug.security import check_password_hash, generate_password_hash

from ppe_registry import (
    PPE_ITEMS,
    VIOLATION_LABELS,
    absence_item_for_class,
    map_absence_classes,
    map_model_classes,
    ppe_item_for_class,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("KITCHEN_SOP_DATA_DIR") or BASE_DIR).expanduser().resolve()
DB_PATH = DATA_DIR / "sop_database.db"
INSTANCE_DIR = DATA_DIR / "instance"
EVIDENCE_DIR = DATA_DIR / "evidence"
DEFAULT_USERNAME = os.environ.get("KITCHEN_SOP_ADMIN_USER") or "admin"
DEFAULT_PASSWORD = os.environ.get("KITCHEN_SOP_ADMIN_PASSWORD") or "Admin@1234"
EVIDENCE_JPEG_QUALITY = 82
MAX_EVIDENCE_FILES = 2000
VIOLATION_STREAK = 6
CLEAR_STREAK = 3
CHEF_CONFIRM_FRAMES = 4
# Keep a confirmed chef ID alive through brief occlusion / association gaps.
TRACK_MISS_CONFIRMED = 160
TRACK_MISS_UNCONFIRMED = 2
# Time-based track lifetime (detector cycles vary from 0.1 s to 2 s on CPU).
# A hidden chef is remembered without being reported as in view.
TRACK_KEEP_SECONDS = 6.0
FRAME_STALE_SECONDS = 3.0
# How often open chef sessions are written to the database.
SESSION_SAVE_SECONDS = 5.0
ALERT_COOLDOWN = 45
# Once PPE is saved for a chef, keep that result until the next recheck.
PPE_RECHECK_SECONDS = 3.0
PPE_RECHECK_FRAMES = 5
PERSON_CONF = 0.58
PPE_CONF = 0.38
# Absence classes ("Bare Hand", "Bare Hair") need to be fairly sure before they count against a chef.
ABSENCE_CONF = 0.45
DETECT_IMGSZ = 640
# The PPE model may run at a different size; larger is more accurate but slower on CPU.
PPE_IMGSZ = int(os.environ.get("PPE_IMGSZ") or 640)
# Background detector: how long a camera keeps analysing after the last viewer leaves.
ENGINE_IDLE_SECONDS = 20.0
MIN_PERSON_HEIGHT_RATIO = 0.24
MIN_PERSON_WIDTH_RATIO = 0.08
MIN_PERSON_AREA_RATIO = 0.045
MIN_PERSON_ASPECT = 1.35
MAX_PERSON_ASPECT = 4.2
MATCH_IOU_WEIGHT = 0.65
MATCH_CENTER_WEIGHT = 0.35
MATCH_MIN_SCORE = 0.22
STATUS_COLORS = {
    "COMPLIANT": (69, 122, 78),
    "VIOLATION": (42, 66, 184),
    "PENDING": (40, 170, 220),
    "UNKNOWN": (110, 110, 110),
}
PERSON_MODEL_PATH = BASE_DIR / "yolov8n.pt"
# Original 2-class weights (Glove, Hairnet). Kept untouched as the fallback.
LEGACY_PPE_MODEL_PATH = BASE_DIR / "noheadcapmissingdataset.pt"
# Written by train_ppe_model.py once a training run finishes.
TRAINED_PPE_MODEL_PATH = BASE_DIR / "models" / "kitchen_sop_ppe.pt"
TRAINED_PPE_REPORT_PATH = BASE_DIR / "models" / "kitchen_sop_ppe.json"


def resolve_ppe_model_path():
    """PPE_MODEL_PATH env var, then the trained Kitchen SOP weights, then the legacy weights."""
    override = (os.environ.get("PPE_MODEL_PATH") or "").strip()
    if override:
        path = Path(override)
        return path if path.is_absolute() else BASE_DIR / path
    if TRAINED_PPE_MODEL_PATH.exists():
        return TRAINED_PPE_MODEL_PATH
    return LEGACY_PPE_MODEL_PATH


def resolve_ppe_aux_paths(primary_names):
    """Extra PPE weights that fill SOP gaps the primary file does not cover.

    Default auto-pick (when PPE_AUX_MODELS is unset):
      - models/hf_apron_best.pt           → Apron / no_apron
      - models/kitchen_sop_mask.pt        → Trained Face Mask / NO-Mask (preferred)
      - models/hf_safetyvision_v2_best.pt → Fallback Face Mask / NO-Mask
    Override with a semicolon-separated list of paths in PPE_AUX_MODELS, or set it to
    "-" to disable auxiliaries.
    """
    override = (os.environ.get("PPE_AUX_MODELS") or "").strip()
    if override == "-":
        return []
    if override:
        paths = []
        for part in override.split(";"):
            part = part.strip()
            if not part:
                continue
            path = Path(part)
            paths.append(path if path.is_absolute() else BASE_DIR / path)
        return paths
    covered = set(map_model_classes(primary_names or {}))
    paths = []
    apron = BASE_DIR / "models" / "hf_apron_best.pt"
    trained_mask = BASE_DIR / "models" / "kitchen_sop_mask.pt"
    fallback_mask = BASE_DIR / "models" / "hf_safetyvision_v2_best.pt"
    if "apron" not in covered and apron.exists():
        paths.append(apron)
    if "face_mask" not in covered:
        if trained_mask.exists():
            paths.append(trained_mask)
        elif fallback_mask.exists():
            paths.append(fallback_mask)
    return paths


PPE_MODEL_PATH = resolve_ppe_model_path()
# Which SOP items the kitchen requires. Loaded from sop_rules at startup; an item is
# only enforced when it is required here AND the loaded PPE model can detect it.
SOP_REQUIRED = {key: True for key in PPE_ITEMS}
KITCHEN_STATIONS = (
    "Prep station",
    "Fryer / hot oil",
    "Cook line",
    "Packaging",
    "Pass / expo",
    "Cold storage",
)
# Kitchen head covers accepted on the kitchen line (matched by model class name).
KITCHEN_HEADWEAR = {
    "chef_cap": "Chef Cap",
    "net_cap": "Net Cap",
    "bouffant_cap": "Bouffant Cap",
    "skull_cap": "Skull Cap",
    "visor_cap": "Visor Cap",
    "kitchen_cap": "Kitchen Cap",
}
app = Flask(__name__)
INSTANCE_DIR.mkdir(parents=True, exist_ok=True)
secret_path = INSTANCE_DIR / "secret.key"
if not secret_path.exists():
    secret_path.write_text(secrets.token_hex(32), encoding="utf-8")
# Prefer environment secret in production; fall back to local instance file for Windows dev.
app.secret_key = (os.environ.get("FLASK_SECRET_KEY") or secret_path.read_text(encoding="utf-8")).strip()
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.environ.get("SESSION_COOKIE_SECURE", "").lower() in {"1", "true", "yes"},
    PERMANENT_SESSION_LIFETIME=timedelta(hours=12),
)

db_lock = threading.Lock()
infer_lock = threading.Lock()
login_attempts = {}


def db_connect():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def db_execute(sql, params=(), fetch="all"):
    with db_lock:
        conn = db_connect()
        try:
            cur = conn.execute(sql, params)
            if fetch == "one":
                row = cur.fetchone()
                data = dict(row) if row else None
            elif fetch == "all":
                data = [dict(row) for row in cur.fetchall()]
            else:
                data = cur.lastrowid
            conn.commit()
            return data
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()


def _table_columns(conn, table):
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}


def _add_column(conn, table, column, definition):
    if column not in _table_columns(conn, table):
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


def migrate_db(conn):
    """Additive migrations only — never drop user data."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS schema_version (
            version INTEGER PRIMARY KEY,
            applied_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            display_name TEXT,
            role TEXT NOT NULL DEFAULT 'operator',
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS cameras (
            id INTEGER PRIMARY KEY,
            user_id INTEGER NOT NULL,
            name TEXT NOT NULL,
            location TEXT,
            connection_type TEXT NOT NULL,
            stream_url TEXT,
            protocol TEXT,
            host TEXT,
            port INTEGER,
            username TEXT,
            password TEXT,
            stream_path TEXT,
            device_index INTEGER,
            enabled INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS alerts (
            id INTEGER PRIMARY KEY,
            timestamp TEXT,
            issue TEXT,
            camera TEXT
        );
        """
    )
    _add_column(conn, "users", "is_active", "INTEGER NOT NULL DEFAULT 1")
    _add_column(conn, "cameras", "health_status", "TEXT NOT NULL DEFAULT 'UNKNOWN'")
    _add_column(conn, "cameras", "health_message", "TEXT")
    _add_column(conn, "cameras", "last_seen_at", "TEXT")
    _add_column(conn, "cameras", "detection_paused", "INTEGER NOT NULL DEFAULT 0")
    for column, definition in (
        ("camera_id", "INTEGER"),
        ("user_id", "INTEGER"),
        ("chef_label", "TEXT"),
        ("violation_type", "TEXT"),
        ("status", "TEXT NOT NULL DEFAULT 'NEW'"),
        ("severity", "TEXT NOT NULL DEFAULT 'MEDIUM'"),
        ("evidence_path", "TEXT"),
        ("confidence", "REAL"),
        ("resolved_at", "TEXT"),
        ("resolved_by", "INTEGER"),
        ("notes", "TEXT"),
    ):
        _add_column(conn, "alerts", column, definition)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_cameras_user ON cameras(user_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_alerts_camera ON alerts(camera_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_alerts_time ON alerts(timestamp)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_alerts_type ON alerts(violation_type)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_alerts_status ON alerts(status)")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS sop_rules (
            id INTEGER PRIMARY KEY,
            station TEXT,
            require_net_cap INTEGER NOT NULL DEFAULT 1,
            require_gloves INTEGER NOT NULL DEFAULT 1,
            require_apron INTEGER NOT NULL DEFAULT 0,
            require_face_mask INTEGER NOT NULL DEFAULT 0,
            violation_confirm_frames INTEGER NOT NULL DEFAULT 6,
            recovery_frames INTEGER NOT NULL DEFAULT 3,
            min_person_conf REAL NOT NULL DEFAULT 0.58,
            min_ppe_conf REAL NOT NULL DEFAULT 0.38,
            updated_at TEXT NOT NULL
        );
        """
    )
    existing_rules = conn.execute("SELECT id FROM sop_rules LIMIT 1").fetchone()
    if existing_rules is None:
        conn.execute(
            """
            INSERT INTO sop_rules (
                station, require_net_cap, require_gloves, require_apron, require_face_mask,
                violation_confirm_frames, recovery_frames, min_person_conf, min_ppe_conf, updated_at
            ) VALUES (NULL, 1, 1, 1, 1, ?, ?, ?, ?, ?)
            """,
            (VIOLATION_STREAK, CLEAR_STREAK, PERSON_CONF, PPE_CONF, now_text()),
        )
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS chef_sessions (
            id INTEGER PRIMARY KEY,
            track_uid TEXT UNIQUE NOT NULL,
            camera_id INTEGER,
            user_id INTEGER,
            chef_label TEXT,
            first_seen TEXT NOT NULL,
            last_seen TEXT NOT NULL,
            duration_s REAL NOT NULL DEFAULT 0,
            cycles INTEGER NOT NULL DEFAULT 0,
            last_status TEXT,
            worst_status TEXT,
            violation_cycles INTEGER NOT NULL DEFAULT 0,
            items_json TEXT,
            ended INTEGER NOT NULL DEFAULT 0,
            updated_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_chef_sessions_camera ON chef_sessions(camera_id);
        CREATE INDEX IF NOT EXISTS idx_chef_sessions_seen ON chef_sessions(first_seen);
        """
    )
    backfill_alert_rows(conn)
    current = conn.execute("SELECT MAX(version) AS v FROM schema_version").fetchone()["v"] or 0
    target = 7
    if current < 6:
        # v6: apron and face mask become part of the kitchen SOP. One-time switch-on;
        # they are still only enforced once the loaded PPE model can detect them.
        conn.execute("UPDATE sop_rules SET require_apron = 1, require_face_mask = 1 WHERE station IS NULL")
    if current < target:
        conn.execute(
            "INSERT INTO schema_version (version, applied_at) VALUES (?, ?)",
            (target, now_text()),
        )


def infer_violation_type(issue):
    text = (issue or "").lower()
    if "glove" in text:
        return "missing_gloves"
    if "apron" in text:
        return "missing_apron"
    if "mask" in text:
        return "missing_face_mask"
    if any(word in text for word in ("net cap", "hairnet", "head cover", "kitchen cap", "chef cap")):
        return "missing_net_cap"
    return None


def infer_chef_label(issue):
    match = re.search(r"(Chef\s+\d+(?:\s*,\s*Chef\s+\d+)*)", issue or "", flags=re.I)
    return match.group(1) if match else None


def backfill_alert_rows(conn):
    """Fill missing ownership / type fields on older alert rows (no deletes)."""
    cameras = {
        row["name"]: dict(row)
        for row in conn.execute("SELECT id, name, user_id, location FROM cameras").fetchall()
    }
    rows = conn.execute(
        """
        SELECT id, issue, camera, camera_id, user_id, chef_label, violation_type, status, severity
        FROM alerts
        """
    ).fetchall()
    for row in rows:
        updates = {}
        if not row["violation_type"]:
            inferred = infer_violation_type(row["issue"])
            if inferred:
                updates["violation_type"] = inferred
        if not row["chef_label"]:
            chef = infer_chef_label(row["issue"])
            if chef:
                updates["chef_label"] = chef
        if not row["status"]:
            updates["status"] = "NEW"
        if not row["severity"]:
            updates["severity"] = "MEDIUM"
        cam = cameras.get(row["camera"]) if row["camera"] else None
        if cam:
            if row["camera_id"] is None:
                updates["camera_id"] = cam["id"]
            if row["user_id"] is None:
                updates["user_id"] = cam["user_id"]
        if not updates:
            continue
        assignments = ", ".join(f"{key} = ?" for key in updates)
        conn.execute(
            f"UPDATE alerts SET {assignments} WHERE id = ?",
            (*updates.values(), row["id"]),
        )


def init_db():
    with db_lock:
        conn = db_connect()
        try:
            migrate_db(conn)
            existing = conn.execute("SELECT id FROM users LIMIT 1").fetchone()
            if existing is None:
                conn.execute(
                    """
                    INSERT INTO users (username, password_hash, display_name, role, created_at, is_active)
                    VALUES (?, ?, ?, ?, ?, 1)
                    """,
                    (
                        DEFAULT_USERNAME,
                        generate_password_hash(DEFAULT_PASSWORD),
                        "Administrator",
                        "admin",
                        now_text(),
                    ),
                )
            conn.commit()
        finally:
            conn.close()


def now_text():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def iter_ppe_models():
    """Loaded PPE detectors: primary first, then auxiliaries that fill SOP gaps."""
    return list(ppe_models)


def ppe_class_map():
    """{item_key: model class name} across every loaded PPE weight file."""
    mapping = {}
    for entry in iter_ppe_models():
        for key, name in entry["items"].items():
            mapping.setdefault(key, name)
    return mapping


def ppe_absence_map():
    """{item_key: class_name} for absence classes across every loaded PPE weight file."""
    mapping = {}
    for entry in iter_ppe_models():
        for key, name in entry["absences"].items():
            mapping.setdefault(key, name)
    return mapping


def ppe_item_sources():
    """{item_key: weight file name} — which file first provided each SOP class."""
    sources = {}
    for entry in iter_ppe_models():
        for key in entry["items"]:
            sources.setdefault(key, entry["path"].name)
        for key in entry["absences"]:
            sources.setdefault(f"absent:{key}", entry["path"].name)
    return sources


def active_ppe_items():
    """SOP items enforced right now: required by the rules AND detectable by a loaded model."""
    supported = ppe_class_map()
    return [key for key in PPE_ITEMS if key in supported and SOP_REQUIRED.get(key)]


def ppe_capabilities():
    """What the loaded models can and cannot check, read from their class lists."""
    supported = ppe_class_map()
    sources = ppe_item_sources()
    caps = {}
    for key, meta in PPE_ITEMS.items():
        is_supported = key in supported
        required = bool(SOP_REQUIRED.get(key))
        caps[key] = {
            "label": meta["label"],
            "supported": is_supported,
            "model_class": supported.get(key),
            "model_file": sources.get(key),
            "required": required,
            "enforced": is_supported and required,
        }
    # Head cover styles no available weights distinguish. Listed so the UI can say so.
    for key in ("chef_cap", "bouffant_cap", "skull_cap", "visor_cap", "kitchen_cap"):
        caps[key] = {
            "label": KITCHEN_HEADWEAR[key],
            "supported": False,
            "model_class": None,
            "model_file": None,
            "required": False,
            "enforced": False,
        }
    return caps


def ppe_model_info():
    """Primary file, auxiliaries, and only the four wearable classes."""
    entries = iter_ppe_models()
    supported = ppe_class_map()
    classes = [str(supported[key]) for key in PPE_ITEMS if key in supported]
    info = {
        "loaded": bool(entries),
        "file": PPE_MODEL_PATH.name,
        "files": [entry["path"].name for entry in entries],
        "is_trained_sop_model": PPE_MODEL_PATH == TRAINED_PPE_MODEL_PATH,
        "classes": classes,
        "sop_items": list(ppe_class_map()),
        "report": None,
    }
    if info["is_trained_sop_model"] and TRAINED_PPE_REPORT_PATH.is_file():
        try:
            info["report"] = json.loads(TRAINED_PPE_REPORT_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print(f"Could not read {TRAINED_PPE_REPORT_PATH.name}: {exc}")
    return info


discover_cache = {}
discover_cache_lock = threading.Lock()


def load_model(path):
    if not path.exists():
        print(f"Missing model file: {path.name}")
        return None
    try:
        return YOLO(str(path))
    except Exception as exc:
        print(f"Could not load {path.name}: {exc}")
        return None


person_model = load_model(PERSON_MODEL_PATH)
ppe_model = load_model(PPE_MODEL_PATH)


def _ppe_entry(path, model, exclude_items=()):
    items = {key: name for key, name in map_model_classes(model.names).items() if key not in exclude_items}
    absences = {key: name for key, name in map_absence_classes(model.names).items() if key in items}
    class_ids = [
        index
        for index, name in model.names.items()
        if ppe_item_for_class(name) in items or absence_item_for_class(name) in absences
    ]
    return {
        "path": Path(path),
        "model": model,
        "items": items,
        "absences": absences,
        # Restrict auxiliary models to the four SOP wearables and internal
        # missing/bare evidence. Goggles, hardhats, safety vests, etc. cannot
        # be returned by inference.
        "class_ids": class_ids,
    }


ppe_models = []
if ppe_model is not None:
    primary = _ppe_entry(PPE_MODEL_PATH, ppe_model)
    if primary["items"]:
        ppe_models.append(primary)
    for aux_path in resolve_ppe_aux_paths(ppe_model.names):
        if aux_path.resolve() == Path(PPE_MODEL_PATH).resolve():
            continue
        if any(entry["path"].resolve() == aux_path.resolve() for entry in ppe_models):
            continue
        aux = load_model(aux_path)
        if aux is None:
            continue
        # A specialist owns both positive and negative evidence for its item.
        # Do not let a mask model's glove classes override the glove specialist.
        entry = _ppe_entry(aux_path, aux, exclude_items=ppe_class_map())
        if not entry["items"]:
            print(f"Skipping PPE auxiliary {aux_path.name}: no new SOP classes")
            continue
        ppe_models.append(entry)
        print(
            f"PPE auxiliary {aux_path.name}: "
            + ", ".join(f"{k}←{v}" for k, v in sorted(entry["items"].items()))
            + (
                (" | absences " + ", ".join(f"{k}←{v}" for k, v in sorted(entry["absences"].items())))
                if entry["absences"]
                else ""
            )
        )
if ppe_models:
    print(
        "PPE coverage: "
        + ", ".join(
            f"{PPE_ITEMS[k]['label']} ({ppe_item_sources().get(k)})"
            for k in PPE_ITEMS
            if k in ppe_class_map()
        )
        or "(none)"
    )


def login_required(view):
    @wraps(view)
    def wrapper(*args, **kwargs):
        if g.user:
            return view(*args, **kwargs)
        if request.path.startswith("/api/") or request.path.endswith("/stream"):
            return ("Unauthorized", 401)
        return redirect(url_for("login"))

    return wrapper


def admin_required(view):
    @wraps(view)
    def wrapper(*args, **kwargs):
        if not g.user:
            return redirect(url_for("login"))
        if g.user["role"] != "admin":
            flash("Only an administrator can do that.", "error")
            return redirect(url_for("settings"))
        return view(*args, **kwargs)

    return wrapper


def ensure_csrf_token():
    token = session.get("_csrf_token")
    if not token:
        token = secrets.token_hex(24)
        session["_csrf_token"] = token
    return token


def csrf_ok():
    expected = session.get("_csrf_token") or ""
    provided = request.form.get("csrf_token") or request.headers.get("X-CSRF-Token") or ""
    return bool(expected) and bool(provided) and secrets.compare_digest(expected, provided)


@app.context_processor
def inject_csrf():
    return {"csrf_token": ensure_csrf_token}


@app.context_processor
def inject_ppe():
    return {
        "ppe_capabilities": ppe_capabilities(),
        "ppe_model_info": ppe_model_info(),
        "ppe_items": PPE_ITEMS,
    }


@app.before_request
def load_user():
    g.user = None
    ensure_csrf_token()
    if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
        # JSON camera test + form posts must carry the session CSRF token.
        if not csrf_ok():
            if request.path.startswith("/api/") or request.path.endswith("/test") or request.is_json:
                return jsonify(ok=False, message="CSRF check failed. Refresh the page."), 400
            flash("Your form expired. Please try again.", "error")
            return redirect(request.referrer or url_for("login"))
    user_id = session.get("user_id")
    if not user_id:
        return
    g.user = db_execute("SELECT * FROM users WHERE id = ?", (user_id,), "one")
    if g.user is None:
        session.clear()
        return
    # Deactivated accounts lose their session immediately.
    if int(g.user.get("is_active", 1) or 0) != 1:
        session.clear()
        g.user = None


def can_access(camera):
    return g.user["role"] == "admin" or camera["user_id"] == g.user["id"]


def cameras_for_current_user():
    if g.user["role"] == "admin":
        return db_execute(
            """
            SELECT c.*, u.username AS owner_username, u.display_name AS owner_display
            FROM cameras c
            JOIN users u ON u.id = c.user_id
            ORDER BY c.id DESC
            """
        )
    return db_execute(
        """
        SELECT c.*, u.username AS owner_username, u.display_name AS owner_display
        FROM cameras c
        JOIN users u ON u.id = c.user_id
        WHERE c.user_id = ?
        ORDER BY c.id DESC
        """,
        (g.user["id"],),
    )


def get_camera(camera_id):
    return db_execute(
        """
        SELECT c.*, u.username AS owner_username, u.display_name AS owner_display
        FROM cameras c
        JOIN users u ON u.id = c.user_id
        WHERE c.id = ?
        """,
        (camera_id,),
        "one",
    )


def recent_alerts(camera_id=None, limit=12):
    clauses = []
    params = []
    if g.user["role"] != "admin":
        clauses.append("user_id = ?")
        params.append(g.user["id"])
    if camera_id is not None:
        clauses.append("camera_id = ?")
        params.append(camera_id)
    sql = "SELECT * FROM alerts"
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += " ORDER BY id DESC LIMIT ?"
    params.append(limit)
    return db_execute(sql, tuple(params))


def count_alerts_today():
    start = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    end = start + timedelta(days=1)
    params = [start.strftime("%Y-%m-%d %H:%M:%S"), end.strftime("%Y-%m-%d %H:%M:%S")]
    sql = "SELECT COUNT(*) AS n FROM alerts WHERE timestamp >= ? AND timestamp < ?"
    if g.user["role"] != "admin":
        sql += " AND user_id = ?"
        params.append(g.user["id"])
    row = db_execute(sql, tuple(params), "one")
    return row["n"] if row else 0


def dashboard_stats(cameras):
    """Live + DB-backed overview numbers (never hardcoded sample data)."""
    total = len(cameras)
    online = sum(1 for cam in cameras if cam.get("enabled") and (cam.get("health_status") or "") == "ONLINE")
    offline = sum(
        1
        for cam in cameras
        if cam.get("enabled") and (cam.get("health_status") or "UNKNOWN") in {"OFFLINE", "ERROR", "UNKNOWN", "CONNECTING"}
    )
    paused = sum(1 for cam in cameras if cam.get("detection_paused"))
    enabled = sum(1 for cam in cameras if cam.get("enabled"))
    open_violations = 0
    clauses = ["status != 'RESOLVED'"]
    params = []
    if g.user["role"] != "admin":
        clauses.append("user_id = ?")
        params.append(g.user["id"])
    row = db_execute(
        f"SELECT COUNT(*) AS n FROM alerts WHERE {' AND '.join(clauses)}",
        tuple(params),
        "one",
    )
    open_violations = row["n"] if row else 0
    today = count_alerts_today()
    # Rough compliance proxy from last 24h: resolved share is not available live,
    # so use 100% when no breaches today, else scale by open vs today volume.
    if today <= 0 and open_violations <= 0:
        compliance_pct = 100
    elif today <= 0:
        compliance_pct = max(0, 100 - min(100, open_violations * 5))
    else:
        compliance_pct = max(0, round(100 - min(100, (today / max(enabled, 1)) * 12)))
    return {
        "total_cameras": total,
        "online_cameras": online,
        "offline_cameras": offline,
        "enabled_cameras": enabled,
        "paused_cameras": paused,
        "active_violations": open_violations,
        "breaches_today": today,
        "compliance_pct": compliance_pct,
        # Chef counts require active streams; expose 0 until a live feed reports.
        "chefs_detected": 0,
        "chefs_compliant": 0,
    }


def default_password_active():
    if DEFAULT_USERNAME != "admin" or DEFAULT_PASSWORD != "Admin@1234":
        return False
    user = db_execute("SELECT password_hash FROM users WHERE username = ?", (DEFAULT_USERNAME,), "one")
    return bool(user and check_password_hash(user["password_hash"], DEFAULT_PASSWORD))


def greeting():
    hour = datetime.now().hour
    if hour < 12:
        return "Good morning"
    if hour < 17:
        return "Good afternoon"
    return "Good evening"


def clean(value, limit):
    return (value or "").strip()[:limit]


def connection_label(camera):
    kind = camera.get("connection_type")
    if kind == "webcam":
        return "Webcam"
    if kind == "url":
        return "Stream link"
    return (camera.get("protocol") or "ip").upper()


def build_source(camera):
    kind = camera.get("connection_type")
    if kind == "webcam":
        try:
            index = int(camera.get("device_index") if camera.get("device_index") is not None else 0)
        except (TypeError, ValueError):
            return None, "Device number must be a whole number."
        if index < 0 or index > 10:
            return None, "Device number must be from 0 to 10."
        return index, None

    if kind == "url":
        url = clean(camera.get("stream_url"), 400)
        if not re.match(r"^(rtsp|rtsps|http|https)://\S+$", url, re.I):
            return None, "Paste a full rtsp://, http://, or https:// link."
        return url, None

    if kind == "ip":
        protocol = (camera.get("protocol") or "rtsp").lower()
        if protocol not in {"rtsp", "http", "https"}:
            return None, "Choose RTSP, HTTP, or HTTPS."
        host = clean(camera.get("host"), 120)
        if not re.match(r"^[A-Za-z0-9.\-]+$", host or ""):
            return None, "Enter the camera address, such as 192.168.1.20."
        port_raw = camera.get("port")
        port = None
        if port_raw not in (None, ""):
            try:
                port = int(port_raw)
            except (TypeError, ValueError):
                return None, "Port must be a number."
            if port < 1 or port > 65535:
                return None, "Port must be between 1 and 65535."
        username = clean(camera.get("username"), 80)
        password = camera.get("password") or ""
        if len(password) > 128:
            return None, "Password is too long."
        path = clean(camera.get("stream_path"), 200)
        if path and not re.match(r"^[A-Za-z0-9._~:/?&=%+\-]*$", path):
            return None, "Stream path has characters this form cannot use."
        if path and not path.startswith("/") and not path.startswith("?"):
            path = "/" + path
        auth = ""
        if username or password:
            auth = quote(username, safe="")
            if password:
                auth += ":" + quote(password, safe="")
            auth += "@"
        port_text = f":{port}" if port else ""
        return f"{protocol}://{auth}{host}{port_text}{path}", None

    return None, "Choose how this camera should connect."


def mask_source(camera):
    source, error = build_source(camera)
    if error:
        return "Not configured"
    if isinstance(source, int):
        return f"Webcam {source}"
    return re.sub(r"//([^/@:]+):([^/@]+)@", r"//\1:••••@", source)


def redact_stream_url(url):
    url = url or ""
    return re.sub(r"//([^/@:]+):([^/@]+)@", r"//\1:••••@", url)


def public_camera(camera):
    owner = camera.get("owner_display") or camera.get("owner_username") or ""
    raw_url = camera.get("stream_url") or ""
    return {
        "id": camera["id"],
        "user_id": camera["user_id"],
        "name": camera["name"],
        "location": camera.get("location") or "",
        "connection_type": camera["connection_type"],
        # Never send embedded credentials to the browser.
        "stream_url": redact_stream_url(raw_url),
        "protocol": camera.get("protocol") or "",
        "host": camera.get("host") or "",
        "port": camera.get("port"),
        "username": camera.get("username") or "",
        "stream_path": camera.get("stream_path") or "",
        "device_index": camera.get("device_index"),
        "enabled": bool(camera.get("enabled")),
        "detection_paused": bool(camera.get("detection_paused")),
        "health_status": camera.get("health_status") or "UNKNOWN",
        "health_message": camera.get("health_message") or "",
        "has_password": bool(camera.get("password")),
        "owner_display": owner,
        "label": connection_label(camera),
        "preview": mask_source(camera),
    }


def draft_from_form():
    port = clean(request.form.get("port"), 6)
    device = clean(request.form.get("device_index"), 3)
    return {
        "camera_id": clean(request.form.get("camera_id"), 12),
        "name": clean(request.form.get("name"), 80),
        "location": clean(request.form.get("location"), 80),
        "connection_type": request.form.get("connection_type") or "webcam",
        "stream_url": clean(request.form.get("stream_url"), 400),
        "protocol": request.form.get("protocol") or "rtsp",
        "host": clean(request.form.get("host"), 120),
        "port": int(port) if port.isdigit() else "",
        "username": clean(request.form.get("username"), 80),
        "password": request.form.get("password") or "",
        "clear_password": bool(request.form.get("clear_password")),
        "stream_path": clean(request.form.get("stream_path"), 200),
        "device_index": int(device) if device.isdigit() else 0,
        "enabled": bool(request.form.get("enabled")),
        "owner_id": request.form.get("owner_id") or "",
    }


def camera_fields(existing=None, require_name=True):
    draft = draft_from_form()
    name = draft["name"]
    if not name:
        if require_name:
            return None, "Give the camera a name."
        name = "Camera"
    kind = draft["connection_type"]
    if kind not in {"webcam", "url", "ip"}:
        return None, "Choose how this camera should connect."

    password = draft["password"]
    if draft["clear_password"]:
        password = ""
    elif password == "" and existing and kind == "ip":
        password = existing.get("password") or ""

    payload = {
        "name": name,
        "location": draft["location"],
        "connection_type": kind,
        "stream_url": None,
        "protocol": None,
        "host": None,
        "port": None,
        "username": None,
        "password": None,
        "stream_path": None,
        "device_index": None,
        "enabled": 1 if draft["enabled"] else 0,
    }
    if kind == "webcam":
        payload["device_index"] = draft["device_index"]
    elif kind == "url":
        url = draft["stream_url"]
        if existing and ("••••" in url or url == ""):
            url = existing.get("stream_url") or url
        payload["stream_url"] = url
    else:
        payload.update(
            {
                "protocol": draft["protocol"],
                "host": draft["host"],
                "port": draft["port"] if draft["port"] != "" else None,
                "username": draft["username"],
                "password": password,
                "stream_path": draft["stream_path"],
            }
        )

    source, error = build_source(payload)
    if error:
        return None, error
    payload["_source"] = source

    if g.user["role"] == "admin":
        try:
            owner_id = int(draft["owner_id"] or g.user["id"])
        except ValueError:
            return None, "Choose which account owns this camera."
        owner = db_execute("SELECT id FROM users WHERE id = ?", (owner_id,), "one")
        if not owner:
            return None, "That account no longer exists."
        payload["user_id"] = owner_id
    elif existing:
        payload["user_id"] = existing["user_id"]
    else:
        payload["user_id"] = g.user["id"]
    return payload, None


def users_with_counts():
    return db_execute(
        """
        SELECT u.*,
               (SELECT COUNT(*) FROM cameras c WHERE c.user_id = u.id) AS camera_count
        FROM users u
        ORDER BY u.id
        """
    )


def too_many_attempts(username):
    moment = time.time()
    attempts = [stamp for stamp in login_attempts.get(username, []) if moment - stamp < 300]
    login_attempts[username] = attempts
    return len(attempts) >= 8


def open_capture(source):
    capture = cv2.VideoCapture()
    if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
        capture.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 8000)
        capture.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 8000)
    if isinstance(source, int):
        if not capture.open(int(source), cv2.CAP_DSHOW):
            capture.release()
            capture = cv2.VideoCapture(int(source))
        return capture
    capture.open(source, cv2.CAP_FFMPEG)
    try:
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass
    return capture


class FrameHub:
    """One capture per camera, shared by every open page."""

    def __init__(self, source):
        self.source = source
        self.users = 0
        self.frame = None
        self.frame_sequence = 0
        self.captured_at = None
        self.running = False
        self.status = "CONNECTING"
        self.message = "Connecting"
        self.lock = threading.Lock()
        self.thread = None

    def start(self):
        with self.lock:
            self.users += 1
            self.running = True
            if self.status in {"OFFLINE", "ERROR"}:
                self.status = "CONNECTING"
                self.message = "Reconnecting"
            alive = self.thread is not None and self.thread.is_alive()
            if not alive:
                self.thread = threading.Thread(target=self._loop, daemon=True)
                self.thread.start()

    def stop(self):
        with self.lock:
            self.users = max(0, self.users - 1)
            if self.users == 0:
                self.running = False
                self.frame = None
                self.status = "PAUSED"
                self.message = "No active viewers"

    def latest(self):
        return self.latest_sample()[1]

    def latest_sample(self, after=None):
        """Return the newest fresh capture, unless this consumer has already used it."""
        with self.lock:
            if self.frame is None or time.monotonic() - self.captured_at > FRAME_STALE_SECONDS:
                return None, None
            if self.frame_sequence == after:
                return self.frame_sequence, None
            return self.frame_sequence, self.frame.copy()

    def health(self):
        with self.lock:
            return {"status": self.status, "message": self.message, "users": self.users}

    def _set_health(self, status, message):
        self.status = status
        self.message = message

    def _loop(self):
        capture = None
        misses = 0
        try:
            while True:
                with self.lock:
                    if not self.running:
                        break
                if capture is None or not capture.isOpened():
                    with self.lock:
                        self._set_health("CONNECTING", "Opening camera")
                    capture = open_capture(self.source)
                    if not capture.isOpened():
                        capture.release()
                        capture = None
                        with self.lock:
                            self._set_health("OFFLINE", "Camera did not open")
                        time.sleep(1.5)
                        continue
                ok, frame = capture.read()
                if not ok or frame is None:
                    misses += 1
                    with self.lock:
                        self.frame = None
                        self._set_health("ERROR", "Waiting for frames")
                    if misses > 15:
                        capture.release()
                        capture = None
                        misses = 0
                    time.sleep(0.15)
                    continue
                misses = 0
                with self.lock:
                    self.frame = frame
                    self.frame_sequence += 1
                    self.captured_at = time.monotonic()
                    self._set_health("ONLINE", "Receiving frames")
                time.sleep(0.01)
        finally:
            if capture is not None:
                capture.release()
            with self.lock:
                self.frame = None
                if self.users == 0:
                    self._set_health("PAUSED", "No active viewers")
                else:
                    self._set_health("OFFLINE", "Capture stopped")


frame_hubs = {}
frame_hubs_lock = threading.Lock()


def hub_key(source):
    return source if isinstance(source, int) else str(source)


def acquire_hub(source):
    with frame_hubs_lock:
        hub = frame_hubs.get(hub_key(source))
        if hub is None:
            hub = FrameHub(source)
            frame_hubs[hub_key(source)] = hub
        hub.start()
        return hub


def release_hub(source):
    with frame_hubs_lock:
        hub = frame_hubs.get(hub_key(source))
        if hub is not None:
            hub.stop()


def shutdown_frame_hubs():
    with frame_hubs_lock:
        hubs = list(frame_hubs.values())
        frame_hubs.clear()
    for hub in hubs:
        with hub.lock:
            hub.running = False
            hub.users = 0
            hub.status = "OFFLINE"
            hub.message = "Application shutting down"


def probe_source(source):
    with frame_hubs_lock:
        hub = frame_hubs.get(hub_key(source))
        if hub is not None and hub.users > 0 and hub.latest() is not None:
            return True, "A frame came through. This camera can be attached."
    holder = {}

    def worker():
        capture = open_capture(source)
        try:
            if not capture.isOpened():
                holder["ok"] = False
                holder["message"] = "The camera did not open. Check the address, port, username, and password."
                return
            ok, frame = capture.read()
            if ok and frame is not None:
                holder["ok"] = True
                holder["message"] = "A frame came through. This camera can be attached."
            else:
                holder["ok"] = False
                holder["message"] = "The camera opened, but no picture arrived."
        except Exception as exc:
            print(f"Camera probe failed: {exc}")
            holder["ok"] = False
            holder["message"] = "Could not open that camera."
        finally:
            capture.release()

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    thread.join(8)
    if thread.is_alive():
        return False, "No response within 8 seconds. Check the address, port, username, and password."
    return holder.get("ok", False), holder.get("message", "The camera did not open.")


def fit_width(frame, width=960):
    height, current = frame.shape[:2]
    if current <= width:
        return frame
    scale = width / current
    return cv2.resize(frame, (width, int(height * scale)))


def encode_frame(image):
    ok, buffer = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
    if not ok:
        return b""
    return b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"


def placeholder(message):
    image = np.full((540, 960, 3), (22, 19, 17), dtype=np.uint8)
    cv2.putText(image, "Kitchen SOP", (32, 250), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (231, 215, 200), 2, cv2.LINE_AA)
    cv2.putText(image, message, (32, 300), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (210, 196, 184), 1, cv2.LINE_AA)
    return image


def box_area(box):
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def intersection_area(first, second):
    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])
    if x2 <= x1 or y2 <= y1:
        return 0
    return (x2 - x1) * (y2 - y1)


def iou(first, second):
    inter = intersection_area(first, second)
    if inter <= 0:
        return 0.0
    union = box_area(first) + box_area(second) - inter
    return inter / union if union else 0.0


def mostly_inside(inner, outer, ratio=0.15):
    area = box_area(inner)
    if area <= 0:
        return False
    return intersection_area(inner, outer) / area >= ratio


def center(box):
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def point_in(box, point):
    return box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]


def head_region(box):
    x1, y1, x2, y2 = box
    width = x2 - x1
    height = y2 - y1
    return (
        int(x1 - 0.2 * width),
        int(y1 - 0.35 * height),
        int(x2 + 0.2 * width),
        int(y1 + 0.55 * height),
    )


def hand_region(box):
    x1, y1, x2, y2 = box
    height = y2 - y1
    return (int(x1 - 0.12 * (x2 - x1)), int(y1 + 0.28 * height), int(x2 + 0.12 * (x2 - x1)), int(y2 + 0.08 * height))


def expand_box(box, scale=0.12):
    x1, y1, x2, y2 = box
    width = x2 - x1
    height = y2 - y1
    return (
        int(x1 - width * scale),
        int(y1 - height * scale),
        int(x2 + width * scale),
        int(y2 + height * scale),
    )


def xyxy_of(box):
    x1, y1, x2, y2 = box.xyxy[0].tolist()
    return (int(x1), int(y1), int(x2), int(y2))


def classify_headwear(class_name):
    """Only a hairnet-type class counts as a head cover (shown as Net Cap)."""
    if ppe_item_for_class(class_name) == "net_cap":
        return KITCHEN_HEADWEAR["net_cap"]
    return None


def association_score(box_a, box_b):
    """Prefer overlapping boxes; compare displacement to the people, not the room."""
    overlap = iou(box_a, box_b)
    ca = center(box_a)
    cb = center(box_b)
    dist = ((ca[0] - cb[0]) ** 2 + (ca[1] - cb[1]) ** 2) ** 0.5
    norm = max(1.0, *(math.hypot(box[2] - box[0], box[3] - box[1]) for box in (box_a, box_b)))
    center_score = max(0.0, 1.0 - (dist / norm))
    return MATCH_IOU_WEIGHT * overlap + MATCH_CENTER_WEIGHT * center_score


def compliance_status(track, active=None):
    """Independent per-chef status with temporal smoothing.

    `active` is the list of SOP items enforced right now (required by the rules
    and detectable by the loaded model). With nothing to enforce the honest
    answer is UNKNOWN, never COMPLIANT.
    """
    if not track.get("confirmed"):
        return "UNKNOWN"
    if active is None:
        active = active_ppe_items()
    if not active:
        return "UNKNOWN"
    states = track.get("ppe") or {}
    missing = [key for key in active if not (states.get(key) or {}).get("ok")]
    if not missing:
        return "COMPLIANT"
    # Require sustained misses before declaring VIOLATION (avoids flicker).
    if any((states.get(key) or {}).get("miss", 0) >= VIOLATION_STREAK for key in missing):
        return "VIOLATION"
    return "PENDING"


def item_is_missing(track, key):
    """True once an item has been absent long enough to count as a violation."""
    if track.get("ppe_locked"):
        # Between rechecks the saved result is authoritative.
        return not bool((track.get("ppe_saved") or {}).get(key))
    state = (track.get("ppe") or {}).get(key) or {}
    return (not state.get("ok")) and state.get("miss", 0) >= VIOLATION_STREAK


def headwear_score(person, item):
    head = head_region(person)
    box = item["box"]
    cx, cy = center(box)
    x1, y1, x2, y2 = person
    upper = (x1, y1, x2, int(y1 + 0.48 * (y2 - y1)))
    if not (point_in(head, (cx, cy)) or point_in(upper, (cx, cy)) or mostly_inside(box, head, 0.1)):
        return 0.0
    score = iou(box, head) * 3.0 + iou(box, upper) * 1.5
    if mostly_inside(box, head, 0.12):
        score += 1.2
    if point_in(head, (cx, cy)):
        score += 0.8
    score += float(item.get("conf", 0)) * 0.5
    return score


def glove_score(person, item):
    """Score how well a glove box belongs to this chef.

    Accepts gloves anywhere on the mid/lower person box (and a little below it), so
    blue, white, latex and nitrile gloves still count when hands are near the edge
    of a close-up frame.
    """
    hands = hand_region(person)
    body = expand_box(person, 0.08)
    x1, y1, x2, y2 = person
    height = max(1, y2 - y1)
    lower = (int(x1 - 0.2 * (x2 - x1)), int(y1 + 0.35 * height), int(x2 + 0.2 * (x2 - x1)), int(y2 + 0.25 * height))
    box = item["box"]
    cx, cy = center(box)
    # Gloves belong on the mid/lower body, never on the head.
    if cy < y1 + 0.18 * height:
        return 0.0
    if not (
        point_in(hands, (cx, cy))
        or point_in(lower, (cx, cy))
        or point_in(body, (cx, cy))
        or mostly_inside(box, hands, 0.08)
        or mostly_inside(box, lower, 0.08)
    ):
        return 0.0
    score = iou(box, hands) * 3.2 + iou(box, lower) * 2.4 + iou(box, body) * 0.6
    if mostly_inside(box, hands, 0.1) or mostly_inside(box, lower, 0.1):
        score += 1.2
    # Tiny hand-sized glove boxes that sit on this person still count.
    if box_area(box) < 0.08 * box_area(person) and point_in(expand_box(person, 0.12), (cx, cy)):
        score += 0.8
    score += float(item.get("conf", 0)) * 0.5
    return score


def torso_region(box):
    x1, y1, x2, y2 = box
    width = x2 - x1
    height = y2 - y1
    return (int(x1 - 0.05 * width), int(y1 + 0.18 * height), int(x2 + 0.05 * width), int(y2 + 0.05 * height))


def apron_score(person, item):
    """Aprons sit on the torso, below the head."""
    torso = torso_region(person)
    box = item["box"]
    cx, cy = center(box)
    if cy < person[1] + 0.2 * (person[3] - person[1]):
        return 0.0
    if not (point_in(torso, (cx, cy)) or mostly_inside(box, torso, 0.5)):
        return 0.0
    score = iou(box, torso) * 3.0
    if mostly_inside(box, torso, 0.6):
        score += 0.8
    score += float(item.get("conf", 0)) * 0.5
    return score


def mask_score(person, item):
    """Face masks sit on the head, in the upper part of the person box."""
    head = head_region(person)
    box = item["box"]
    cx, cy = center(box)
    if cy > person[1] + 0.6 * (person[3] - person[1]):
        return 0.0
    if not point_in(head, (cx, cy)):
        return 0.0
    score = iou(box, head) * 3.0 + 0.8
    if mostly_inside(box, head, 0.6):
        score += 0.6
    score += float(item.get("conf", 0)) * 0.5
    return score


PPE_SCORE_FUNCTIONS = {
    "net_cap": headwear_score,
    "gloves": glove_score,
    "apron": apron_score,
    "face_mask": mask_score,
}


def assign_items(people, items, score_fn, max_per_person=1):
    """Give each PPE item to at most one person so multiple chefs stay separate."""
    pairs = []
    # Gloves are small and often sit on the edge of the person box; a slightly lower
    # bar keeps colour-varied gloves attached to the right chef.
    min_score = 0.18 if score_fn is glove_score else 0.25
    for person_index, person in enumerate(people):
        for item_index, item in enumerate(items):
            score = score_fn(person, item)
            if score > min_score:
                pairs.append((score, person_index, item_index))
    pairs.sort(reverse=True, key=lambda row: row[0])
    used_items = set()
    counts = {index: 0 for index in range(len(people))}
    result = {index: [] for index in range(len(people))}
    for score, person_index, item_index in pairs:
        if item_index in used_items:
            continue
        if counts[person_index] >= max_per_person:
            continue
        used_items.add(item_index)
        counts[person_index] += 1
        result[person_index].append(items[item_index])
    return result


def nms_boxes(boxes, threshold=0.45):
    if not boxes:
        return []
    ordered = sorted(boxes, key=lambda item: item.get("conf", 0.0), reverse=True)
    kept = []
    for candidate in ordered:
        if any(iou(candidate["box"], winner["box"]) >= threshold for winner in kept):
            continue
        kept.append(candidate)
    return kept


def looks_like_hand_not_chef(box, frame_h, frame_w, gloves):
    """Reject hand / arm false persons that YOLO sometimes labels as people."""
    x1, y1, x2, y2 = box
    width = max(1, x2 - x1)
    height = max(1, y2 - y1)
    aspect = height / width
    area_ratio = (width * height) / float(frame_h * frame_w)

    if height < frame_h * MIN_PERSON_HEIGHT_RATIO:
        return True
    if width < frame_w * MIN_PERSON_WIDTH_RATIO:
        return True
    if area_ratio < MIN_PERSON_AREA_RATIO:
        return True
    # Close-up upper-body webcam shots are short/wide; still treat them as chefs so
    # glove checks can run when hands are in frame. Keep rejecting tiny hand boxes.
    close_up = area_ratio >= 0.20 and width >= frame_w * 0.32 and height >= frame_h * 0.32
    if aspect < MIN_PERSON_ASPECT or aspect > MAX_PERSON_ASPECT:
        if not (close_up and 0.55 <= aspect <= MAX_PERSON_ASPECT):
            return True
    # Hands are usually low in the frame and short.
    if y1 > frame_h * 0.55 and height < frame_h * 0.42 and not close_up:
        return True
    for glove in gloves:
        gbox = glove["box"]
        overlap = iou(box, gbox)
        if overlap >= 0.28 and height < frame_h * 0.45:
            return True
        if mostly_inside(box, expand_box(gbox, 0.35), 0.65) and aspect < 1.8:
            return True
        # A "person" box that is basically just the glove region.
        if mostly_inside(gbox, box, 0.55) and area_ratio < 0.12 and aspect < 1.8:
            return True
    return False


def is_valid_chef_person(box, conf, frame_h, frame_w, gloves):
    if conf < PERSON_CONF:
        return False
    if looks_like_hand_not_chef(box, frame_h, frame_w, gloves):
        return False
    return True


def empty_detections():
    return {key: [] for key in PPE_ITEMS}


def _collect_ppe_boxes(model_result, names, frame_h, frame_w, detections, negatives):
    """Append PPE / absence boxes from one YOLO result into the shared maps."""
    for box in model_result.boxes or []:
        rect = xyxy_of(box)
        if box_area(rect) < 90:
            continue
        conf = float(box.conf[0]) if box.conf is not None else 0.0
        class_name = names[int(box.cls[0])]
        key = ppe_item_for_class(class_name)
        if key is None:
            absent = absence_item_for_class(class_name)
            if absent is not None and conf >= ABSENCE_CONF:
                negatives[absent].append({"box": rect, "label": str(class_name), "conf": conf})
            continue
        if conf < PPE_CONF:
            continue
        if key == "gloves":
            gw = rect[2] - rect[0]
            gh = rect[3] - rect[1]
            # Ignore huge glove boxes that are really whole torsos.
            if gw * gh > frame_h * frame_w * 0.18:
                continue
        elif key == "apron":
            if box_area(rect) < frame_h * frame_w * 0.004:
                continue
        detections[key].append({"box": rect, "label": PPE_ITEMS[key]["label"], "conf": conf})


def raw_detect(frame):
    """Detect chefs, every SOP PPE class any loaded model provides, absence
    evidence (e.g. "Bare Hand", "no_apron", "NO-Mask").

    Multiple PPE weight files may run: the primary Kitchen SOP / hairnet-gloves
    model, plus auxiliaries that fill Apron and Face Mask when the primary file
    does not contain those classes. Only the four wearable categories are exposed;
    absence classes are internal evidence. Boxes are merged and NMS'd.
    """
    result = {
        "people": [],
        "person_confs": [],
        "detections": empty_detections(),
        "negatives": empty_detections(),
        "objects": {},
    }
    models = iter_ppe_models()
    if person_model is None or not models:
        return result

    frame_h, frame_w = frame.shape[:2]
    person_ids = [index for index, name in person_model.names.items() if str(name).lower() == "person"]
    if not person_ids:
        raise ValueError("The person model has no person class")
    with infer_lock:
        person_result = person_model.predict(
            frame,
            classes=person_ids,
            conf=PERSON_CONF,
            iou=0.45,
            verbose=False,
            imgsz=DETECT_IMGSZ,
            device="cpu",
        )[0]
        person_candidates = []
        for box in person_result.boxes or []:
            rect = xyxy_of(box)
            conf = float(box.conf[0]) if box.conf is not None else 0.0
            if is_valid_chef_person(rect, conf, frame_h, frame_w, []):
                person_candidates.append({"box": rect, "conf": conf})
        if not person_candidates:
            return result
        ppe_results = []
        for entry in models:
            ppe_results.append(
                (
                    entry,
                    entry["model"].predict(
                        frame,
                        classes=entry["class_ids"],
                        conf=min(PPE_CONF, ABSENCE_CONF),
                        iou=0.4,
                        verbose=False,
                        imgsz=PPE_IMGSZ,
                        device="cpu",
                    )[0],
                )
            )

    detections = result["detections"]
    negatives = result["negatives"]
    for entry, ppe_result in ppe_results:
        _collect_ppe_boxes(ppe_result, entry["model"].names, frame_h, frame_w, detections, negatives)

    for key in detections:
        detections[key] = nms_boxes(detections[key], 0.4)
        negatives[key] = nms_boxes(negatives[key], 0.4)
    gloves = detections["gloves"]

    person_candidates = [
        item for item in person_candidates
        if not looks_like_hand_not_chef(item["box"], frame_h, frame_w, gloves)
    ]
    person_candidates = nms_boxes(person_candidates, 0.5)
    person_candidates.sort(key=lambda item: item["box"][0])
    result["people"] = [item["box"] for item in person_candidates]
    result["person_confs"] = [float(item.get("conf", 0.0)) for item in person_candidates]
    return result


class LineTracker:
    """Per-camera chef IDs with sticky PPE status and a 3s recheck cycle.

    Flow for each chef:
    1. Confirm the person, then acquire PPE with the usual short streaks.
    2. Once every required item is settled (YES or NO), save that result.
    3. Hold the saved result for PPE_RECHECK_SECONDS — brief misses do not flicker,
       but a sustained absence clears a false YES early.
    4. After 3s, sample a few frames again and overwrite the saved result.
    """

    def __init__(self):
        self.tracks = []
        self.next_id = 1
        self.active_items = None
        # Confirmed chefs that left the frame; drained by the engine to close their session.
        self.finished = []

    def _new_track(self, person, person_conf):
        now = time.time()
        track = {
            "id": self.next_id,
            "uid": uuid.uuid4().hex[:16],
            "first_seen": now,
            "last_seen": now,
            "cycles": 0,
            "item_yes": {key: 0 for key in PPE_ITEMS},
            "item_no": {key: 0 for key in PPE_ITEMS},
            "status_counts": {},
            "box": person,
            "seen": True,
            "miss": 0,
            "hits": 1,
            "confirmed": False,
            "person_conf": person_conf,
            "ppe": {
                key: {"ok": False, "streak": 0, "miss": 0, "conf": 0.0, "count": 0}
                for key in PPE_ITEMS
            },
            "ppe_locked": False,
            "ppe_saved": {},
            "ppe_checked_at": None,
            "recheck_frames": 0,
            "recheck_hits": {key: 0 for key in PPE_ITEMS},
            "recheck_misses": {key: 0 for key in PPE_ITEMS},
            "hold_hit": {key: 0 for key in PPE_ITEMS},
            "hold_miss": {key: 0 for key in PPE_ITEMS},
            "status": "UNKNOWN",
        }
        self.next_id += 1
        return track

    def _sync_ppe_from_saved(self, track, active):
        saved = track.get("ppe_saved") or {}
        for key in active:
            ok = bool(saved.get(key))
            state = track["ppe"][key]
            state["ok"] = ok
            state["miss"] = 0 if ok else VIOLATION_STREAK
            state["streak"] = CLEAR_STREAK if ok else 0

    def _lock_ppe(self, track, active, now):
        track["ppe_saved"] = {key: bool(track["ppe"][key]["ok"]) for key in active}
        track["ppe_locked"] = True
        track["ppe_checked_at"] = now
        track["recheck_frames"] = 0
        track["recheck_hits"] = {key: 0 for key in PPE_ITEMS}
        track["recheck_misses"] = {key: 0 for key in PPE_ITEMS}
        track["hold_hit"] = {key: 0 for key in PPE_ITEMS}
        track["hold_miss"] = {key: 0 for key in PPE_ITEMS}
        self._sync_ppe_from_saved(track, active)

    def _apply_ppe(self, track, found, active, negative=None):
        """`found` = PPE boxes on this chef; `negative` = absence boxes ("Bare Hand").

        A frame that shows the bare body part counts as two misses: the model is
        telling us the item is absent, not merely failing to see it.
        """
        now = time.time()
        negative = negative or {}
        for key in PPE_ITEMS:
            state = track["ppe"][key]
            items = found.get(key) or []
            state["count"] = len(items)
            state["conf"] = max((float(item.get("conf", 0.0)) for item in items), default=0.0)
            state["bare"] = len(negative.get(key) or [])

        def miss_weight(key):
            return 2 if negative.get(key) else 1

        if not track.get("ppe_locked"):
            # First pass: gather a stable YES/NO for every enforced item, then save it.
            for key in PPE_ITEMS:
                state = track["ppe"][key]
                items = found.get(key) or []
                if items and not negative.get(key):
                    state["streak"] += 1
                    state["miss"] = 0
                    if track["confirmed"] and state["streak"] >= CLEAR_STREAK:
                        state["ok"] = True
                else:
                    state["miss"] += miss_weight(key)
                    state["streak"] = 0
                    if state["miss"] >= VIOLATION_STREAK:
                        state["ok"] = False
            if track["confirmed"] and active:
                settled = all(
                    track["ppe"][key]["ok"] or track["ppe"][key]["miss"] >= VIOLATION_STREAK
                    for key in active
                )
                if settled:
                    self._lock_ppe(track, active, now)
        else:
            checked_at = track["ppe_checked_at"]
            holding = (now - checked_at) < PPE_RECHECK_SECONDS
            saved = dict(track.get("ppe_saved") or {})
            hold_hit = track.setdefault("hold_hit", {key: 0 for key in PPE_ITEMS})
            hold_miss = track.setdefault("hold_miss", {key: 0 for key in PPE_ITEMS})
            if holding:
                # Brief misses keep the saved YES. Sustained absence clears a false YES
                # early so bare hands are not stuck as Gloves: YES until the next cycle.
                for key in active:
                    if found.get(key) and not negative.get(key):
                        hold_hit[key] = int(hold_hit.get(key) or 0) + 1
                        hold_miss[key] = 0
                        if hold_hit[key] >= CLEAR_STREAK:
                            saved[key] = True
                    else:
                        hold_hit[key] = 0
                        hold_miss[key] = int(hold_miss.get(key) or 0) + miss_weight(key)
                        if hold_miss[key] >= VIOLATION_STREAK:
                            saved[key] = False
                track["ppe_saved"] = saved
                self._sync_ppe_from_saved(track, active)
                track["recheck_frames"] = 0
                track["recheck_hits"] = {key: 0 for key in PPE_ITEMS}
            else:
                # Apply the configured thresholds during rechecks as well. Ambiguous
                # evidence keeps the previous verdict rather than inventing a change.
                track["recheck_frames"] += 1
                hits, misses = track["recheck_hits"], track["recheck_misses"]
                for key in active:
                    if found.get(key) and not negative.get(key):
                        hits[key] += 1
                        misses[key] = 0
                        if hits[key] >= CLEAR_STREAK:
                            saved[key] = True
                    else:
                        hits[key] = 0
                        misses[key] += miss_weight(key)
                        if misses[key] >= VIOLATION_STREAK:
                            saved[key] = False
                track["ppe_saved"] = saved
                self._sync_ppe_from_saved(track, active)
                if track["recheck_frames"] >= max(PPE_RECHECK_FRAMES, CLEAR_STREAK, VIOLATION_STREAK):
                    track["ppe_checked_at"] = now
                    track["recheck_frames"] = 0
                    track["hold_hit"], track["hold_miss"] = hits, misses
                    track["recheck_hits"] = dict.fromkeys(PPE_ITEMS, 0)
                    track["recheck_misses"] = dict.fromkeys(PPE_ITEMS, 0)

        track["status"] = compliance_status(track, active)

    def update(self, people, detections, person_confs=None, negatives=None):
        """`detections` maps SOP item keys (see PPE_ITEMS) to detected boxes;
        `negatives` maps the same keys to absence boxes ("Bare Hand")."""
        detections = detections or {}
        negatives = negatives or {}
        active = tuple(active_ppe_items())
        now = time.time()
        expired = [track for track in self.tracks if now - track["last_seen"] > TRACK_KEEP_SECONDS]
        self.finished.extend(track for track in expired if track["confirmed"])
        self.tracks = [track for track in self.tracks if now - track["last_seen"] <= TRACK_KEEP_SECONDS]
        used_tracks = set()
        for track in self.tracks:
            track["seen"] = False
            if active != self.active_items:
                track["ppe_locked"] = False
                track["ppe_saved"] = {}
                for state in track["ppe"].values():
                    state.update(ok=False, streak=0, miss=0)
        self.active_items = active

        item_maps = {
            key: assign_items(
                people,
                detections.get(key) or [],
                PPE_SCORE_FUNCTIONS[key],
                max_per_person=PPE_ITEMS[key]["max_per_person"],
            )
            for key in PPE_ITEMS
        }
        negative_maps = {
            key: assign_items(
                people,
                negatives.get(key) or [],
                PPE_SCORE_FUNCTIONS[key],
                max_per_person=2,
            )
            for key in PPE_ITEMS
        }
        person_confs = person_confs or [0.0] * len(people)
        pairs = []
        for person_index, person in enumerate(people):
            for index, track in enumerate(self.tracks):
                score = association_score(person, track["box"])
                if score > MATCH_MIN_SCORE:
                    pairs.append((score, person_index, index))
        matches = {}
        for _, person_index, index in sorted(pairs, reverse=True):
            if person_index not in matches and index not in used_tracks:
                matches[person_index] = index
                used_tracks.add(index)

        for person_index, person in enumerate(people):
            best_idx = matches.get(person_index)
            found = {key: item_maps[key].get(person_index, []) for key in PPE_ITEMS}
            negative = {key: negative_maps[key].get(person_index, []) for key in PPE_ITEMS}
            conf = float(person_confs[person_index]) if person_index < len(person_confs) else 0.0

            if best_idx is None:
                track = self._new_track(person, conf)
                self.tracks.append(track)
            else:
                track = self.tracks[best_idx]
                track["box"] = person
                track["seen"] = True
                track["miss"] = 0
                track["hits"] = track.get("hits", 0) + 1
                track["person_conf"] = conf
                if track["hits"] >= CHEF_CONFIRM_FRAMES:
                    track["confirmed"] = True
            track["last_seen"] = now
            self._apply_ppe(track, found, active, negative)
            self._record_stats(track, active)

        now = time.time()
        alive = []
        for track in self.tracks:
            if track["seen"]:
                alive.append(track)
                continue
            track["miss"] += 1
            if track.get("confirmed"):
                # Remember a hidden chef briefly (same ID on return), then forget.
                keep = (now - track.get("last_seen", now)) <= TRACK_KEEP_SECONDS and track["miss"] <= TRACK_MISS_CONFIRMED
            else:
                # Unconfirmed boxes that vanish are noise: drop them fast.
                keep = track["miss"] <= TRACK_MISS_UNCONFIRMED
            if keep:
                alive.append(track)
            elif track.get("confirmed"):
                self.finished.append(track)
        self.tracks = alive

        drawings = []
        person_reports = []
        for key, meta in PPE_ITEMS.items():
            for item in detections.get(key) or []:
                conf_txt = f" {item.get('conf', 0):.0%}" if item.get("conf") else ""
                drawings.append(
                    {
                        "box": item["box"],
                        "lines": [f"{meta['label']}{conf_txt}"],
                        "color": meta["color"],
                        "kind": "gear",
                    }
                )
            # Absence classes remain internal evidence. Do not draw separate
            # Bare Hand / Bare Hair / NO-Mask / no_apron boxes: the visible
            # detector is intentionally limited to the four wearable items.

        for track in sorted(self.tracks, key=lambda row: row["box"][0]):
            if not track["confirmed"] or not track["seen"]:
                continue
            label = f"Chef {track['id']}"
            if not self.is_ready(track, active):
                # Hold the verdict until the first full PPE check has finished.
                drawings.append(
                    {
                        "box": track["box"],
                        "lines": [f"{label} - checking..."],
                        "color": STATUS_COLORS["UNKNOWN"],
                        "kind": "person",
                    }
                )
                person_reports.append(
                    {
                        "id": track["id"],
                        "uid": track["uid"],
                        "label": label,
                        "status": "PENDING",
                        "items": {},
                        "missing": [],
                        "person_conf": track.get("person_conf", 0.0),
                        "ppe_locked": False,
                        "next_check_s": None,
                    }
                )
                continue
            status = track.get("status") or compliance_status(track, active)
            track["status"] = status
            color = STATUS_COLORS.get(status, STATUS_COLORS["UNKNOWN"])
            item_texts = []
            for key in active:
                state = track["ppe"][key]
                if state["ok"]:
                    answer = "YES"
                elif item_is_missing(track, key):
                    answer = "NO"
                else:
                    answer = "..."
                item_texts.append(f"{PPE_ITEMS[key]['label']}: {answer}")
            lines = [f"{label} - {status}"]
            if not item_texts:
                lines.append("No PPE checks configured")
            elif len(item_texts) <= 2:
                lines.extend(item_texts)
            else:
                # Two items per line keeps the label compact with 3-4 checks.
                for start in range(0, len(item_texts), 2):
                    lines.append(" | ".join(item_texts[start:start + 2]))
            drawings.append({"box": track["box"], "lines": lines, "color": color, "kind": "person"})
            person_reports.append(
                {
                    "id": track["id"],
                    "uid": track["uid"],
                    "label": label,
                    "status": status,
                    "items": {key: bool(track["ppe"][key]["ok"]) for key in active},
                    "missing": [key for key in active if item_is_missing(track, key)],
                    "person_conf": track.get("person_conf", 0.0),
                    "ppe_locked": bool(track.get("ppe_locked")),
                    "next_check_s": (
                        max(0, int(PPE_RECHECK_SECONDS - (now - track["ppe_checked_at"])))
                        if track.get("ppe_locked") and track.get("ppe_checked_at") is not None
                        else None
                    ),
                }
            )
        return drawings, person_reports

    @staticmethod
    def is_ready(track, active):
        """A chef's verdict is shown only after the first full PPE check settled."""
        if not track.get("confirmed"):
            return False
        return bool(track.get("ppe_locked")) or not active

    def _record_stats(self, track, active):
        """Per-chef running totals kept for the private session record."""
        if not track.get("confirmed"):
            return
        track["cycles"] = int(track.get("cycles") or 0) + 1
        if not self.is_ready(track, active):
            return
        for key in active:
            if track["ppe"][key]["ok"]:
                track["item_yes"][key] += 1
            elif item_is_missing(track, key):
                track["item_no"][key] += 1
        status = track.get("status") or "UNKNOWN"
        track["status_counts"][status] = int(track["status_counts"].get(status) or 0) + 1

    def drain_finished(self):
        rows, self.finished = self.finished, []
        return rows

    def close_all(self):
        """Hand back every confirmed chef (camera stopped / switched)."""
        rows = self.drain_finished() + [track for track in self.tracks if track.get("confirmed")]
        self.tracks = []
        return rows


def save_chef_sessions(camera, tracks, ended):
    """Upsert private per-chef session rows. Never shown in the viewer UI."""
    if not camera or not tracks:
        return
    stamp = now_text()
    for track in tracks:
        if not track.get("confirmed"):
            continue
        counts = track.get("status_counts") or {}
        worst = "UNKNOWN"
        for status in ("COMPLIANT", "PENDING", "VIOLATION"):
            if counts.get(status):
                worst = status
        items = {
            key: {
                "yes": int((track.get("item_yes") or {}).get(key) or 0),
                "no": int((track.get("item_no") or {}).get(key) or 0),
            }
            for key in PPE_ITEMS
        }
        first = float(track.get("first_seen") or time.time())
        last = float(track.get("last_seen") or first)
        try:
            db_execute(
                """
                INSERT INTO chef_sessions (
                    track_uid, camera_id, user_id, chef_label, first_seen, last_seen,
                    duration_s, cycles, last_status, worst_status, violation_cycles,
                    items_json, ended, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(track_uid) DO UPDATE SET
                    last_seen = excluded.last_seen,
                    duration_s = excluded.duration_s,
                    cycles = excluded.cycles,
                    last_status = excluded.last_status,
                    worst_status = excluded.worst_status,
                    violation_cycles = excluded.violation_cycles,
                    items_json = excluded.items_json,
                    ended = excluded.ended,
                    updated_at = excluded.updated_at
                """,
                (
                    track["uid"],
                    camera.get("id"),
                    camera.get("user_id"),
                    f"Chef {track['id']}",
                    datetime.fromtimestamp(first).strftime("%Y-%m-%d %H:%M:%S"),
                    datetime.fromtimestamp(last).strftime("%Y-%m-%d %H:%M:%S"),
                    round(max(0.0, last - first), 1),
                    int(track.get("cycles") or 0),
                    track.get("status") or "UNKNOWN",
                    worst,
                    int(counts.get("VIOLATION") or 0),
                    json.dumps(items),
                    1 if ended else 0,
                    stamp,
                ),
                fetch=None,
            )
        except Exception as exc:
            print(f"Could not save chef session {track.get('uid')}: {exc}")


def draw_overlay(frame, drawings, person_reports, objects=None, footer=None):
    """Draw banner, boxes and labels. Sizes scale with the frame width so the
    text stays readable on 640px webcams and 1280px kitchen cameras alike."""
    height, width = frame.shape[:2]
    scale = max(0.75, min(1.6, width / 960.0))
    chefs = len(person_reports)
    clear = sum(1 for row in person_reports if row.get("status") == "COMPLIANT")
    pending = sum(1 for row in person_reports if row.get("status") == "PENDING")
    problems = [row for row in person_reports if row.get("status") == "VIOLATION"]
    if chefs == 0:
        banner = "Kitchen SOP: no chef in view"
        color = STATUS_COLORS["UNKNOWN"]
    elif problems:
        bits = []
        for row in problems[:3]:
            issues = [PPE_ITEMS[key]["label"] for key in row.get("missing", ())]
            bits.append(f"{row['label']} missing {' & '.join(issues) or 'PPE'}")
        banner = " | ".join(bits)
        if len(problems) > 3:
            banner += f" | +{len(problems) - 3} more"
        color = STATUS_COLORS["VIOLATION"]
    elif pending:
        banner = f"Kitchen SOP: {pending} pending, {clear} clear"
        color = STATUS_COLORS["PENDING"]
    elif clear == chefs:
        banner = f"Kitchen SOP: {chefs} chef{'s' if chefs != 1 else ''} COMPLIANT"
        color = STATUS_COLORS["COMPLIANT"]
    else:
        # Chefs are tracked but no PPE item is both required and detectable.
        banner = "Kitchen SOP: no PPE checks configured"
        color = STATUS_COLORS["UNKNOWN"]

    banner_h = int(44 * scale)
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (width, banner_h), color, -1)
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
    cv2.putText(
        frame,
        banner[:90],
        (int(12 * scale), int(30 * scale)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68 * scale,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    font = 0.5 * scale
    line_h = int(19 * scale)
    used_label_tops = []
    for drawing in drawings:
        x1, y1, x2, y2 = drawing["box"]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width - 1, x2), min(height - 1, y2)
        kind = drawing.get("kind")
        thickness = max(2, int(3 * scale)) if kind == "person" else max(1, int(2 * scale))
        if kind == "bare":
            # Absence evidence: thin red box so it is obviously not a worn item.
            thickness = 1
        cv2.rectangle(frame, (x1, y1), (x2, y2), drawing["color"], thickness)
        lines = drawing.get("lines") or []
        if not lines:
            continue
        label_h = line_h * len(lines) + int(8 * scale)
        label_w = min(width - 4, max(int(110 * scale), int(max(len(line) for line in lines) * 9.5 * scale)))
        top = max(banner_h + 4, y1 - label_h - 4)
        if top + label_h > height - 8:
            top = max(banner_h + 4, min(height - label_h - 2, y2 + 4))
        for _ in range(6):
            if any(abs(top - other) < label_h - 2 for other in used_label_tops):
                top = min(height - label_h - 2, top + label_h + 2)
            else:
                break
        used_label_tops.append(top)
        left = min(max(0, x1), max(0, width - label_w - 2))
        patch = frame[top : top + label_h, left : left + label_w]
        if patch.size:
            tint = np.empty_like(patch)
            tint[:] = drawing["color"]
            cv2.addWeighted(tint, 0.82, patch, 0.18, 0, patch)
        line_y = top + line_h - int(3 * scale)
        for text in lines:
            cv2.putText(
                frame,
                str(text)[:48],
                (left + int(6 * scale), line_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                font,
                (255, 255, 255),
                1 if scale < 1.2 else 2,
                cv2.LINE_AA,
            )
            line_y += line_h

    stamp = datetime.now().strftime("%H:%M:%S")
    if chefs:
        stamp = f"{stamp}  |  {clear}/{chefs} compliant"
        if pending:
            stamp += f"  |  {pending} pending"
        if problems:
            stamp += f"  |  {len(problems)} violation"
    if footer:
        stamp += f"  |  {footer}"
    foot_h = int(26 * scale)
    strip = frame[height - foot_h : height, 0:width]
    if strip.size:
        dark = np.zeros_like(strip)
        cv2.addWeighted(dark, 0.55, strip, 0.45, 0, strip)
    cv2.putText(
        frame,
        stamp[:120],
        (int(12 * scale), height - int(9 * scale)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46 * scale,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )
    return frame



def prune_evidence_if_needed():
    """Keep evidence disk use bounded for lab demos."""
    if not EVIDENCE_DIR.exists():
        return
    files = sorted(EVIDENCE_DIR.rglob("*.jpg"), key=lambda path: path.stat().st_mtime)
    overflow = len(files) - MAX_EVIDENCE_FILES
    for path in files[: max(0, overflow)]:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass


def save_evidence_snapshot(camera, frame, violation_type="violation"):
    """Store a JPEG snapshot under evidence/YYYY-MM-DD/camera_<id>/."""
    if frame is None:
        return None
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    folder = EVIDENCE_DIR / day / f"camera_{camera['id']}"
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%H%M%S_%f")
    safe_type = re.sub(r"[^a-z0-9_]+", "_", (violation_type or "violation").lower())[:40]
    filename = f"{stamp}_{safe_type}.jpg"
    path = folder / filename
    ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), EVIDENCE_JPEG_QUALITY])
    if not ok:
        return None
    path.write_bytes(buffer.tobytes())
    prune_evidence_if_needed()
    # Store path relative to BASE_DIR for portability.
    return str(path.relative_to(BASE_DIR)).replace("\\", "/")


def record_violation(
    camera,
    issue,
    *,
    chef_label=None,
    violation_type=None,
    severity="MEDIUM",
    frame=None,
    confidence=None,
):
    evidence_path = None
    try:
        evidence_path = save_evidence_snapshot(camera, frame, violation_type or "violation")
    except Exception as exc:
        print(f"Evidence snapshot failed: {exc}")
    alert_id = db_execute(
        """
        INSERT INTO alerts (
            timestamp, issue, camera, camera_id, user_id, chef_label, violation_type,
            status, severity, evidence_path, confidence
        ) VALUES (?, ?, ?, ?, ?, ?, ?, 'NEW', ?, ?, ?)
        """,
        (
            now_text(),
            issue,
            camera["name"],
            camera["id"],
            camera["user_id"],
            chef_label,
            violation_type,
            severity,
            evidence_path,
            confidence,
        ),
        fetch=None,
    )
    print(f"Alert saved: {issue} on {camera['name']} (id={alert_id})")
    return alert_id


def update_camera_health(camera_id, status, message=""):
    if status == "ONLINE":
        db_execute(
            """
            UPDATE cameras
            SET health_status = ?, health_message = ?, last_seen_at = ?
            WHERE id = ?
            """,
            (status, message, now_text(), camera_id),
            fetch=None,
        )
    else:
        db_execute(
            """
            UPDATE cameras
            SET health_status = ?, health_message = ?
            WHERE id = ?
            """,
            (status, message, camera_id),
            fetch=None,
        )


def build_live_summary(camera_id, reports, detections, negatives, objects, active, meta):
    """JSON-friendly view of one camera's latest detection cycle for the live strip."""
    detections = detections or {}
    negatives = negatives or {}
    supported = ppe_class_map()
    items = {}
    for key, spec in PPE_ITEMS.items():
        enforced = key in active
        items[key] = {
            "label": spec["label"],
            "icon": spec["icon"],
            "required": bool(SOP_REQUIRED.get(key)),
            "supported": key in supported,
            "enforced": enforced,
            "detected": len(detections.get(key) or []),
            "bare": len(negatives.get(key) or []),
            "worn": sum(1 for row in reports if enforced and row.get("items", {}).get(key) is True),
            "missing": sum(1 for row in reports if key in (row.get("missing") or ())),
            "pending": sum(
                1
                for row in reports
                if enforced and row.get("items", {}).get(key) is not True and key not in (row.get("missing") or ())
            ),
        }
    return {
        "camera_id": camera_id,
        "updated_at": datetime.now().strftime("%H:%M:%S"),
        "chefs": {
            "total": len(reports),
            "compliant": sum(1 for row in reports if row.get("status") == "COMPLIANT"),
            "pending": sum(1 for row in reports if row.get("status") == "PENDING"),
            "violation": sum(1 for row in reports if row.get("status") == "VIOLATION"),
        },
        "items": items,
        # Compatibility field for older frontends; object detection is off.
        "objects": [],
        "people": [
            {
                "id": row["id"],
                "label": row["label"],
                "status": row["status"],
                "items": row.get("items", {}),
                "missing": row.get("missing", []),
                "ready": row.get("status") != "PENDING" or bool(row.get("items")),
            }
            for row in reports
        ],
        "detector": meta,
    }


class DetectionEngine:
    """One background analyser per camera, shared by every viewer.

    The MJPEG streams only draw the latest result, so the video stays smooth
    even when the PPE model needs half a second per frame on the CPU.
    """

    def __init__(self, camera_id):
        self.camera_id = camera_id
        self.lock = threading.Lock()
        self.users = 0
        self.last_release = time.time()
        self.running = False
        self.thread = None
        self.source = None
        self.hub = None
        self.tracker = LineTracker()
        self.last_log = {}
        self.last_session_save = 0.0
        self.result = {
            "drawings": [],
            "reports": [],
            "detections": empty_detections(),
            "negatives": empty_detections(),
            "objects": {},
            "paused": False,
            "unavailable": None,
            "latency_ms": None,
            "fps": None,
            "updated": None,
            "frame_size": None,
        }
        self.summary = None

    # -- lifecycle ---------------------------------------------------------
    def start(self):
        with self.lock:
            self.users += 1
            self.running = True
            alive = self.thread is not None and self.thread.is_alive()
            if not alive:
                self.thread = threading.Thread(target=self._loop, daemon=True, name=f"detect-cam-{self.camera_id}")
                self.thread.start()

    def stop(self):
        with self.lock:
            self.users = max(0, self.users - 1)
            self.last_release = time.time()

    def _should_run(self):
        with self.lock:
            if not self.running:
                return False
            if self.users > 0:
                return True
            return (time.time() - self.last_release) < ENGINE_IDLE_SECONDS

    def shutdown(self):
        with self.lock:
            self.running = False
            self.users = 0

    # -- results -----------------------------------------------------------
    def snapshot(self):
        with self.lock:
            return dict(self.result)

    def live_summary(self):
        with self.lock:
            if self.result["unavailable"]:
                return {"camera_id": self.camera_id, "available": False, "reason": self.result["unavailable"]}
            return dict(self.summary) if self.summary else None

    def current_hub(self):
        with self.lock:
            return self.hub, self.source

    def _publish(self, **fields):
        with self.lock:
            self.result.update(fields)
            self.summary = build_live_summary(
                self.camera_id,
                self.result["reports"],
                self.result["detections"],
                self.result["negatives"],
                self.result["objects"],
                active_ppe_items(),
                {
                    "paused": self.result["paused"],
                    "latency_ms": self.result["latency_ms"],
                    "fps": self.result["fps"],
                    "updated": self.result["updated"],
                    "frame_size": self.result["frame_size"],
                    "person_model": PERSON_MODEL_PATH.name if person_model is not None else None,
                    "ppe_model": PPE_MODEL_PATH.name if ppe_model is not None else None,
                    "ppe_models": [entry["path"].name for entry in iter_ppe_models()],
                    "ppe_items": ppe_class_map(),
                    "ppe_imgsz": PPE_IMGSZ,
                },
            )

    def _switch_source(self, source):
        hub, old = self.current_hub()
        if old is not None:
            release_hub(old)
        save_chef_sessions(get_camera(self.camera_id), self.tracker.close_all(), ended=True)
        new_hub = acquire_hub(source) if source is not None else None
        with self.lock:
            self.hub = new_hub
            self.source = source
            self.tracker = LineTracker()
            self.last_log = {}
        self._clear_result("Waiting for camera frames")

    def _clear_result(self, reason=None, paused=False):
        self._publish(
            drawings=[], reports=[], detections=empty_detections(), negatives=empty_detections(),
            objects={}, paused=paused, unavailable=reason, latency_ms=None, fps=None,
            updated=None, frame_size=None,
        )

    def _persist_sessions(self, camera, now, force=False):
        finished = self.tracker.drain_finished()
        if finished:
            save_chef_sessions(camera, finished, ended=True)
        if force or now - self.last_session_save >= SESSION_SAVE_SECONDS:
            self.last_session_save = now
            save_chef_sessions(camera, [t for t in self.tracker.tracks if t.get("confirmed")], ended=False)

    # -- worker ------------------------------------------------------------
    def _loop(self):
        camera = None
        refresh_at = 0.0
        fps_window = []
        last_sequence = None
        try:
            while self._should_run():
                if time.monotonic() >= refresh_at:
                    camera = get_camera(self.camera_id)
                    refresh_at = time.monotonic() + 0.5
                if not camera or not camera.get("enabled"):
                    if self.source is not None:
                        self._switch_source(None)
                    self._clear_result("Camera turned off")
                    time.sleep(0.5)
                    continue
                source, error = build_source(camera)
                if error or source is None:
                    if self.source is not None:
                        self._switch_source(None)
                    self._clear_result("Camera is not configured")
                    time.sleep(0.5)
                    continue
                if source != self.source:
                    self._switch_source(source)
                    last_sequence = None
                    fps_window.clear()
                hub, _ = self.current_hub()
                if camera.get("detection_paused"):
                    if not self.result["paused"]:
                        save_chef_sessions(camera, self.tracker.close_all(), ended=True)
                        self.last_log.clear()
                        self._clear_result(paused=True)
                    fps_window.clear()
                    time.sleep(0.2)
                    continue
                if person_model is None or not iter_ppe_models():
                    self._clear_result("Detection models are unavailable")
                    time.sleep(0.5)
                    continue
                sequence, frame = hub.latest_sample(last_sequence) if hub is not None else (None, None)
                if sequence is None:
                    if self.result["unavailable"] != "Waiting for camera frames":
                        self._clear_result("Waiting for camera frames")
                    fps_window.clear()
                if frame is None:
                    time.sleep(0.05)
                    continue
                last_sequence = sequence
                frame = fit_width(frame)
                started = time.perf_counter()
                try:
                    found = raw_detect(frame)
                    # Inference can take seconds on CPU. Do not publish or log an
                    # in-flight verdict if the operator changed the camera meanwhile.
                    camera = get_camera(self.camera_id)
                    refresh_at = time.monotonic() + 0.5
                    if (
                        not camera or not camera.get("enabled") or camera.get("detection_paused")
                        or build_source(camera)[0] != source
                    ):
                        self._clear_result("Camera settings changed; waiting for fresh detection")
                        continue
                    drawings, reports = self.tracker.update(
                        found["people"],
                        found["detections"],
                        person_confs=found["person_confs"],
                        negatives=found["negatives"],
                    )
                except Exception as exc:
                    print(f"Detection failed on camera {self.camera_id}: {exc}")
                    self._clear_result("Detection temporarily unavailable")
                    time.sleep(0.5)
                    continue
                latency = (time.perf_counter() - started) * 1000.0
                now = time.time()
                fps_window = [t for t in fps_window if now - t < 5.0] + [now]
                fps = round(len(fps_window) / 5.0, 1)
                self._publish(
                    drawings=drawings,
                    reports=reports,
                    detections=found["detections"],
                    negatives=found["negatives"],
                    objects=found["objects"],
                    paused=False,
                    unavailable=None,
                    latency_ms=round(latency, 1),
                    fps=fps,
                    updated=now,
                    frame_size=list(frame.shape[:2]),
                )
                try:
                    self._log_alerts(camera, frame, drawings, reports, found["objects"], now)
                    self._persist_sessions(camera, now)
                except sqlite3.Error as exc:
                    print(f"Could not save detection data for camera {self.camera_id}: {exc}")
                time.sleep(0.005)
        finally:
            try:
                save_chef_sessions(get_camera(self.camera_id), self.tracker.close_all(), ended=True)
            except Exception as exc:
                print(f"Could not close chef sessions for camera {self.camera_id}: {exc}")
            hub, source = self.current_hub()
            if source is not None:
                release_hub(source)
            self._clear_result("Analyser is not active")
            with self.lock:
                self.hub = None
                self.source = None
                self.running = False

    def _log_alerts(self, camera, frame, drawings, reports, objects, now):
        # A previous chef's alert must not suppress a different chef's breach.
        tracked = {track["uid"] for track in self.tracker.tracks}
        self.last_log = {key: when for key, when in self.last_log.items() if key[0] in tracked}
        due = {}
        for row in reports:
            missing = set(row.get("missing", ())) if row["status"] == "VIOLATION" else set()
            for key in PPE_ITEMS:
                token = row["uid"], key
                if key not in missing:
                    self.last_log.pop(token, None)
                elif now - self.last_log.get(token, float("-inf")) >= ALERT_COOLDOWN:
                    due.setdefault(key, []).append(row)
        if not due:
            return
        snapshot = draw_overlay(frame.copy(), drawings, reports, objects)
        for key, rows in due.items():
            names = ", ".join(row["label"] for row in rows[:4])
            conf = max((row.get("person_conf") or 0.0) for row in rows)
            record_violation(
                camera,
                f"{names}: {PPE_ITEMS[key]['issue']}",
                chef_label=names,
                violation_type=PPE_ITEMS[key]["violation"],
                frame=snapshot,
                confidence=conf,
            )
            for row in rows:
                self.last_log[row["uid"], key] = now


detection_engines = {}
detection_engines_lock = threading.Lock()


def acquire_engine(camera_id):
    with detection_engines_lock:
        engine = detection_engines.get(camera_id)
        if engine is None:
            engine = DetectionEngine(camera_id)
            detection_engines[camera_id] = engine
        engine.start()
        return engine


def release_engine(camera_id):
    with detection_engines_lock:
        engine = detection_engines.get(camera_id)
    if engine is not None:
        engine.stop()


def get_engine(camera_id):
    with detection_engines_lock:
        return detection_engines.get(camera_id)


def shutdown_engines():
    with detection_engines_lock:
        engines = list(detection_engines.values())
        detection_engines.clear()
    for engine in engines:
        engine.shutdown()


def generate_frames(camera_id):
    """MJPEG stream: fresh camera frames with the engine's latest overlay drawn on top."""
    engine = acquire_engine(camera_id)
    misses = 0
    camera = None
    frame_index = 0
    try:
        while True:
            if camera is None or frame_index % 30 == 0:
                camera = get_camera(camera_id)
            if not camera or not camera.get("enabled"):
                message = "Camera removed" if not camera else "Camera turned off"
                camera = None
                yield encode_frame(placeholder(message))
                time.sleep(1)
                frame_index += 1
                continue
            source, error = build_source(camera)
            if error or source is None:
                yield encode_frame(placeholder(error or "Camera is not configured"))
                time.sleep(1)
                frame_index += 1
                continue

            hub, current_source = engine.current_hub()
            if source != current_source:
                hub = None
            frame = hub.latest() if hub is not None else None
            health = hub.health() if hub is not None else {"status": "CONNECTING", "message": "Starting analyser"}
            if frame_index % 40 == 0:
                update_camera_health(camera_id, health.get("status") or "UNKNOWN", health.get("message") or "")
            if frame is None:
                misses += 1
                status = health.get("status") or "OFFLINE"
                message = health.get("message") or ("Camera offline" if misses > 15 else "Waiting for video")
                yield encode_frame(placeholder(f"{status}: {message}"))
                time.sleep(0.25)
                frame_index += 1
                continue

            misses = 0
            frame_index += 1
            frame = fit_width(frame)
            result = engine.snapshot()
            if camera.get("detection_paused") or result.get("paused"):
                cv2.putText(
                    frame,
                    "Detection paused",
                    (16, 36),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (80, 180, 220),
                    2,
                    cv2.LINE_AA,
                )
                yield encode_frame(frame)
                time.sleep(0.04)
                continue
            footer = None
            yield encode_frame(
                draw_overlay(frame, result.get("drawings") or [], result.get("reports") or [], result.get("objects") or {}, footer)
            )
            time.sleep(0.04)
    finally:
        release_engine(camera_id)


def used_webcam_indexes(owner_id=None):
    rows = db_execute(
        """
        SELECT device_index FROM cameras
        WHERE connection_type = 'webcam' AND device_index IS NOT NULL
        """
        + ("" if owner_id is None else " AND user_id = ?"),
        () if owner_id is None else (owner_id,),
    )
    return {int(row["device_index"]) for row in rows if row["device_index"] is not None}


def discover_webcams(limit=8):
    found = []
    busy = used_webcam_indexes()
    for index in range(limit):
        with frame_hubs_lock:
            hub = frame_hubs.get(hub_key(index))
            live = hub is not None and hub.users > 0 and hub.latest() is not None
        if live:
            found.append(
                {
                    "kind": "webcam",
                    "device_index": index,
                    "name": f"Kitchen cam {index + 1}",
                    "location": KITCHEN_STATIONS[index % len(KITCHEN_STATIONS)],
                    "label": "Webcam",
                    "preview": f"Webcam {index}",
                    "already_added": index in busy,
                }
            )
            continue
        capture = open_capture(index)
        try:
            if not capture.isOpened():
                continue
            ok, frame = capture.read()
            if ok and frame is not None:
                found.append(
                    {
                        "kind": "webcam",
                        "device_index": index,
                        "name": f"Kitchen cam {index + 1}",
                        "location": KITCHEN_STATIONS[index % len(KITCHEN_STATIONS)],
                        "label": "Webcam",
                        "preview": f"Webcam {index}",
                        "already_added": index in busy,
                    }
                )
        finally:
            capture.release()
    return found


def discover_nvr_channels(host, username="", password="", protocol="rtsp", port=None, max_channels=8):
    host = clean(host, 120)
    if not re.match(r"^[A-Za-z0-9.\-]+$", host or ""):
        return [], "Enter the recorder or camera address, such as 192.168.1.20."
    protocol = (protocol or "rtsp").lower()
    if protocol not in {"rtsp", "http", "https"}:
        return [], "Choose RTSP, HTTP, or HTTPS."
    if port in (None, ""):
        port = 554 if protocol == "rtsp" else 80
    try:
        port = int(port)
    except (TypeError, ValueError):
        return [], "Port must be a number."

    path_patterns = [
        "/Streaming/Channels/{channel}01",
        "/cam/realmonitor?channel={channel}&subtype=0",
        "/h264/ch{channel}/main/av_stream",
        "/stream{channel}",
        "/live/ch{channel}",
    ]
    found = []
    seen = set()
    for channel in range(1, max_channels + 1):
        for pattern in path_patterns:
            path = pattern.format(channel=channel)
            payload = {
                "connection_type": "ip",
                "protocol": protocol,
                "host": host,
                "port": port,
                "username": username or "",
                "password": password or "",
                "stream_path": path,
            }
            source, error = build_source(payload)
            if error or source in seen:
                continue
            seen.add(source)
            ok, _ = probe_source(source)
            if not ok:
                continue
            found.append(
                {
                    "kind": "ip",
                    "protocol": protocol,
                    "host": host,
                    "port": port,
                    "username": username or "",
                    "password": password or "",
                    "stream_path": path,
                    "name": f"Kitchen cam {channel}",
                    "location": KITCHEN_STATIONS[(channel - 1) % len(KITCHEN_STATIONS)],
                    "label": protocol.upper(),
                    "preview": mask_source(payload),
                    "already_added": False,
                }
            )
            break
    return found, None


def insert_camera(payload):
    return db_execute(
        """
        INSERT INTO cameras (
            user_id, name, location, connection_type, stream_url, protocol, host, port,
            username, password, stream_path, device_index, enabled, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            payload["user_id"],
            payload["name"],
            payload["location"],
            payload["connection_type"],
            payload.get("stream_url"),
            payload.get("protocol"),
            payload.get("host"),
            payload.get("port"),
            payload.get("username"),
            payload.get("password"),
            payload.get("stream_path"),
            payload.get("device_index"),
            payload.get("enabled", 1),
            now_text(),
        ),
        fetch=None,
    )


def render_cameras(draft=None, error=None, discovered=None):
    cameras = [public_camera(camera) for camera in cameras_for_current_user()]
    users = users_with_counts() if g.user["role"] == "admin" else []
    return render_template(
        "cameras.html",
        cameras=cameras,
        users=users,
        draft=draft,
        error=error,
        discovered=discovered or [],
        stations=KITCHEN_STATIONS,
    )


def render_account():
    users = users_with_counts() if g.user["role"] == "admin" else []
    return render_template("account.html", users=users)


@app.route("/login", methods=["GET", "POST"])
def login():
    if g.user:
        return redirect(url_for("dashboard"))
    error = None
    username = ""
    if request.method == "POST":
        username = clean(request.form.get("username"), 32)
        password = request.form.get("password") or ""
        if too_many_attempts(username.lower()):
            error = "Too many tries. Wait a few minutes and try again."
        else:
            user = db_execute("SELECT * FROM users WHERE lower(username) = lower(?)", (username,), "one")
            if user and check_password_hash(user["password_hash"], password):
                if int(user.get("is_active", 1) or 0) != 1:
                    error = "This account is deactivated. Ask an administrator."
                else:
                    session.clear()
                    session.permanent = True
                    session["user_id"] = user["id"]
                    login_attempts.pop(username.lower(), None)
                    return redirect(url_for("dashboard"))
            if error is None:
                login_attempts.setdefault(username.lower(), []).append(time.time())
                error = "That username and password do not match."
    return render_template(
        "login.html",
        error=error,
        username=username,
        show_default_login=default_password_active(),
    )


@app.route("/logout", methods=["POST"])
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/favicon.ico")
def favicon():
    """Browsers request /favicon.ico by default; we ship an SVG icon."""
    icon = BASE_DIR / "static" / "favicon.svg"
    if not icon.is_file():
        abort(404)
    return send_file(icon, mimetype="image/svg+xml")


@app.route("/")
@login_required
def dashboard():
    cameras = [public_camera(camera) for camera in cameras_for_current_user()]
    stats = dashboard_stats(cameras)
    return render_template(
        "dashboard.html",
        greeting=greeting(),
        cameras=cameras,
        stats=stats,
        enabled_count=stats["enabled_cameras"],
        violations_today=stats["breaches_today"],
        alerts=recent_alerts(),
        vision_ready=person_model is not None and bool(iter_ppe_models()),
        stations=KITCHEN_STATIONS,
    )


@app.route("/cameras")
@login_required
def cameras_page():
    return render_cameras()


@app.route("/monitor")
@login_required
def monitor_page():
    cameras = [public_camera(camera) for camera in cameras_for_current_user()]
    return render_template(
        "monitor.html",
        cameras=cameras,
        stations=KITCHEN_STATIONS,
    )


@app.route("/settings")
@login_required
def settings():
    return redirect(url_for("cameras_page"))


@app.route("/account")
@login_required
def account_page():
    return render_account()


@app.route("/cameras/<int:camera_id>")
@login_required
def camera_detail(camera_id):
    camera = get_camera(camera_id)
    if not camera or not can_access(camera):
        flash("That camera is not on your account.", "error")
        return redirect(url_for("dashboard"))
    return render_template(
        "camera.html",
        cam=public_camera(camera),
        alerts=recent_alerts(camera_id),
    )


@app.route("/cameras/<int:camera_id>/stream")
@login_required
def stream(camera_id):
    camera = get_camera(camera_id)
    if not camera or not can_access(camera):
        abort(404)
    response = Response(generate_frames(camera_id), mimetype="multipart/x-mixed-replace; boundary=frame")
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    response.headers["Pragma"] = "no-cache"
    return response


@app.route("/api/cameras/<int:camera_id>/live")
@login_required
def camera_live_api(camera_id):
    """Latest detection summary for one camera (what the live strip shows)."""
    camera = get_camera(camera_id)
    if not camera or not can_access(camera):
        abort(404)
    engine = get_engine(camera_id)
    summary = engine.live_summary() if engine is not None else None
    if not camera.get("enabled"):
        return jsonify({"camera_id": camera_id, "available": False, "reason": "Camera turned off"})
    if camera.get("detection_paused"):
        return jsonify({"camera_id": camera_id, "available": True, "detector": {"paused": True}})
    if summary is None:
        return jsonify({"camera_id": camera_id, "available": False, "reason": "Analyser starting"})
    if summary.get("available") is False:
        return jsonify(summary)
    summary["available"] = True
    summary["health"] = camera.get("health_status") or "UNKNOWN"
    if g.user["role"] != "admin":
        # Detector internals (timings, weight files) are for admins only.
        summary["detector"] = {"paused": bool((summary.get("detector") or {}).get("paused"))}
    return jsonify(summary)


@app.route("/api/alerts")
@login_required
def alerts_api():
    camera_id = request.args.get("camera_id", type=int)
    if camera_id is not None:
        camera = get_camera(camera_id)
        if not camera or not can_access(camera):
            abort(404)
    rows = recent_alerts(camera_id)
    return jsonify(
        [
            {"id": row["id"], "timestamp": row["timestamp"], "issue": row["issue"], "camera": row["camera"]}
            for row in rows
        ]
    )


@app.route("/cameras/save", methods=["POST"])
@login_required
def save_camera():
    camera_id = request.form.get("camera_id", type=int)
    existing = None
    if camera_id:
        existing = get_camera(camera_id)
        if not existing or not can_access(existing):
            flash("That camera is not on your account.", "error")
            return redirect(url_for("cameras_page"))
    payload, error = camera_fields(existing)
    if error:
        return render_cameras(draft_from_form(), error)

    values = (
        payload["user_id"],
        payload["name"],
        payload["location"],
        payload["connection_type"],
        payload["stream_url"],
        payload["protocol"],
        payload["host"],
        payload["port"],
        payload["username"],
        payload["password"],
        payload["stream_path"],
        payload["device_index"],
        payload["enabled"],
    )
    if existing:
        db_execute(
            """
            UPDATE cameras
            SET user_id=?, name=?, location=?, connection_type=?, stream_url=?, protocol=?,
                host=?, port=?, username=?, password=?, stream_path=?, device_index=?, enabled=?
            WHERE id=?
            """,
            (*values, existing["id"]),
            fetch=None,
        )
        flash("Camera updated.", "ok")
    else:
        insert_camera(payload)
        flash("Camera attached to the kitchen floor.", "ok")
    return redirect(url_for("cameras_page"))


@app.route("/cameras/<int:camera_id>/delete", methods=["POST"])
@login_required
def delete_camera(camera_id):
    camera = get_camera(camera_id)
    if not camera or not can_access(camera):
        flash("That camera is not on your account.", "error")
        return redirect(url_for("cameras_page"))
    db_execute("DELETE FROM cameras WHERE id = ?", (camera_id,), fetch=None)
    flash(f"{camera['name']} was removed.", "ok")
    return redirect(url_for("cameras_page"))


@app.route("/cameras/<int:camera_id>/toggle", methods=["POST"])
@login_required
def toggle_camera(camera_id):
    camera = get_camera(camera_id)
    if not camera or not can_access(camera):
        flash("That camera is not on your account.", "error")
        return redirect(url_for("cameras_page"))
    new_state = 0 if camera.get("enabled") else 1
    db_execute("UPDATE cameras SET enabled = ? WHERE id = ?", (new_state, camera_id), fetch=None)
    flash(("Watching " if new_state else "Paused ") + camera["name"] + ".", "ok")
    return redirect(request.referrer or url_for("cameras_page"))


@app.route("/cameras/<int:camera_id>/detection", methods=["POST"])
@login_required
def toggle_detection(camera_id):
    camera = get_camera(camera_id)
    if not camera or not can_access(camera):
        flash("That camera is not on your account.", "error")
        return redirect(url_for("cameras_page"))
    new_state = 0 if camera.get("detection_paused") else 1
    db_execute(
        "UPDATE cameras SET detection_paused = ? WHERE id = ?",
        (new_state, camera_id),
        fetch=None,
    )
    flash(
        ("Detection paused on " if new_state else "Detection resumed on ") + camera["name"] + ".",
        "ok",
    )
    return redirect(request.referrer or url_for("camera_detail", camera_id=camera_id))


@app.route("/cameras/test", methods=["POST"])
@login_required
def test_camera():
    camera_id = request.form.get("camera_id", type=int)
    existing = get_camera(camera_id) if camera_id else None
    if camera_id and (not existing or not can_access(existing)):
        return jsonify(ok=False, message="That camera is not on your account."), 404
    payload, error = camera_fields(existing, require_name=False)
    if error:
        return jsonify(ok=False, message=error)
    ok, message = probe_source(payload["_source"])
    return jsonify(ok=ok, message=message)


def publicize_discovered(items):
    """Store secrets server-side; send only safe fields to the browser."""
    public = []
    with discover_cache_lock:
        for item in items:
            token = secrets.token_hex(12)
            discover_cache[token] = dict(item)
            safe = {key: value for key, value in item.items() if key != "password"}
            safe["discover_id"] = token
            public.append(safe)
    return public


@app.route("/cameras/discover/local", methods=["POST"])
@login_required
def discover_local():
    found = discover_webcams()
    public = publicize_discovered(found)
    return jsonify({"ok": True, "cameras": public, "count": len(public)})


@app.route("/cameras/discover/network", methods=["POST"])
@login_required
def discover_network():
    found, error = discover_nvr_channels(
        host=request.form.get("host"),
        username=request.form.get("username") or "",
        password=request.form.get("password") or "",
        protocol=request.form.get("protocol") or "rtsp",
        port=request.form.get("port"),
    )
    if error:
        return jsonify({"ok": False, "message": error, "cameras": []})
    public = publicize_discovered(found)
    return jsonify({"ok": True, "cameras": public, "count": len(public)})


@app.route("/cameras/discover/add", methods=["POST"])
@login_required
def add_discovered():
    owner_id = g.user["id"]
    if g.user["role"] == "admin" and request.form.get("owner_id"):
        try:
            owner_id = int(request.form.get("owner_id"))
        except ValueError:
            owner_id = g.user["id"]

    discover_id = request.form.get("discover_id") or ""
    cached = None
    if discover_id:
        with discover_cache_lock:
            cached = discover_cache.pop(discover_id, None)

    kind = (cached or {}).get("kind") or request.form.get("kind")
    name = clean(request.form.get("name") or (cached or {}).get("name"), 80) or "Kitchen camera"
    location = clean(request.form.get("location") or (cached or {}).get("location"), 80) or "Prep station"

    if kind == "webcam":
        try:
            device_index = int((cached or {}).get("device_index", request.form.get("device_index")))
        except (TypeError, ValueError):
            flash("That webcam number is not valid.", "error")
            return redirect(url_for("cameras_page"))
        if device_index in used_webcam_indexes(owner_id):
            flash("That webcam is already on this account.", "error")
            return redirect(url_for("cameras_page"))
        insert_camera(
            {
                "user_id": owner_id,
                "name": name,
                "location": location,
                "connection_type": "webcam",
                "device_index": device_index,
                "enabled": 1,
            }
        )
        flash(f"{name} was added.", "ok")
        return redirect(url_for("cameras_page"))

    if kind == "ip":
        src = cached or {}
        payload = {
            "user_id": owner_id,
            "name": name,
            "location": location,
            "connection_type": "ip",
            "protocol": src.get("protocol") or request.form.get("protocol") or "rtsp",
            "host": clean(src.get("host") or request.form.get("host"), 120),
            "port": src.get("port") if src.get("port") is not None else request.form.get("port", type=int),
            "username": clean(src.get("username") or request.form.get("username"), 80),
            "password": src.get("password") or request.form.get("password") or "",
            "stream_path": clean(src.get("stream_path") or request.form.get("stream_path"), 200),
            "enabled": 1,
        }
        source, error = build_source(payload)
        if error:
            flash(error, "error")
            return redirect(url_for("cameras_page"))
        payload["_source"] = source
        insert_camera(payload)
        flash(f"{name} was added.", "ok")
        return redirect(url_for("cameras_page"))

    flash("Could not add that camera.", "error")
    return redirect(url_for("cameras_page"))


def list_incidents(filters=None, limit=200):
    filters = filters or {}
    clauses = []
    params = []
    if g.user["role"] != "admin":
        clauses.append(
            "(a.user_id = ? OR (a.user_id IS NULL AND a.camera IN (SELECT name FROM cameras WHERE user_id = ?)))"
        )
        params.extend([g.user["id"], g.user["id"]])
    if filters.get("camera_id"):
        clauses.append("(a.camera_id = ? OR (a.camera_id IS NULL AND a.camera = (SELECT name FROM cameras WHERE id = ?)))")
        params.extend([filters["camera_id"], filters["camera_id"]])
    if filters.get("status"):
        if filters["status"] == "NEW":
            clauses.append("(a.status = 'NEW' OR a.status IS NULL OR TRIM(COALESCE(a.status, '')) = '')")
        else:
            clauses.append("a.status = ?")
            params.append(filters["status"])
    if filters.get("violation_type"):
        vtype = filters["violation_type"]
        if vtype == "missing_gloves":
            clauses.append("(a.violation_type = ? OR (a.violation_type IS NULL AND lower(COALESCE(a.issue, '')) LIKE '%glove%'))")
            params.append(vtype)
        elif vtype == "missing_net_cap":
            clauses.append(
                "(a.violation_type = ? OR (a.violation_type IS NULL AND ("
                "lower(COALESCE(a.issue, '')) LIKE '%net cap%' OR "
                "lower(COALESCE(a.issue, '')) LIKE '%hairnet%' OR "
                "lower(COALESCE(a.issue, '')) LIKE '%head cover%' OR "
                "lower(COALESCE(a.issue, '')) LIKE '%kitchen cap%' OR "
                "lower(COALESCE(a.issue, '')) LIKE '%chef cap%'"
                ")))"
            )
            params.append(vtype)
        else:
            clauses.append("a.violation_type = ?")
            params.append(vtype)
    if filters.get("q"):
        clauses.append("(a.issue LIKE ? OR a.chef_label LIKE ? OR a.camera LIKE ? OR COALESCE(c.location, '') LIKE ?)")
        needle = f"%{filters['q']}%"
        params.extend([needle, needle, needle, needle])
    if filters.get("date_from"):
        clauses.append("a.timestamp >= ?")
        params.append(filters["date_from"] + " 00:00:00")
    if filters.get("date_to"):
        clauses.append("a.timestamp <= ?")
        params.append(filters["date_to"] + " 23:59:59")
    sql = """
        SELECT a.*,
               COALESCE(c.location, '') AS station,
               COALESCE(NULLIF(TRIM(a.status), ''), 'NEW') AS status_display,
               COALESCE(a.violation_type, '') AS violation_type_display
        FROM alerts a
        LEFT JOIN cameras c ON c.id = a.camera_id
    """
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += " ORDER BY a.id DESC LIMIT ?"
    params.append(limit)
    rows = db_execute(sql, tuple(params))
    for row in rows:
        row["status"] = row.get("status_display") or row.get("status") or "NEW"
        if not row.get("violation_type"):
            row["violation_type"] = infer_violation_type(row.get("issue"))
        if not row.get("chef_label"):
            row["chef_label"] = infer_chef_label(row.get("issue"))
        if not row.get("station"):
            row["station"] = "Kitchen station"
    return rows


def breach_filter_args(filters):
    """Clean query args for export / redirect links."""
    args = {}
    if filters.get("q"):
        args["q"] = filters["q"]
    if filters.get("status"):
        args["status"] = filters["status"]
    if filters.get("violation_type"):
        args["violation_type"] = filters["violation_type"]
    if filters.get("date_from"):
        args["date_from"] = filters["date_from"]
    if filters.get("date_to"):
        args["date_to"] = filters["date_to"]
    if filters.get("camera_id"):
        args["camera_id"] = filters["camera_id"]
    return args


def get_incident(alert_id):
    return db_execute(
        """
        SELECT a.*, c.location AS station, c.user_id AS camera_owner
        FROM alerts a
        LEFT JOIN cameras c ON c.id = a.camera_id
        WHERE a.id = ?
        """,
        (alert_id,),
        "one",
    )


def can_access_incident(alert):
    if not alert:
        return False
    if g.user["role"] == "admin":
        return True
    if alert.get("user_id") == g.user["id"]:
        return True
    if alert.get("camera_id"):
        camera = get_camera(alert["camera_id"])
        return bool(camera and can_access(camera))
    if alert.get("camera"):
        owned = db_execute(
            "SELECT id FROM cameras WHERE name = ? AND user_id = ? LIMIT 1",
            (alert["camera"], g.user["id"]),
            "one",
        )
        return bool(owned)
    return False


def _alert_scope_sql():
    if g.user["role"] == "admin":
        return "", []
    return " AND user_id = ?", [g.user["id"]]


def analytics_payload():
    scope_sql, scope_params = _alert_scope_sql()
    daily = db_execute(
        f"""
        SELECT substr(timestamp, 1, 10) AS day, COUNT(*) AS n
        FROM alerts
        WHERE timestamp IS NOT NULL {scope_sql}
        GROUP BY substr(timestamp, 1, 10)
        ORDER BY day DESC
        LIMIT 14
        """,
        tuple(scope_params),
    )
    daily = list(reversed(daily))
    by_type = db_execute(
        f"""
        SELECT COALESCE(violation_type, 'general') AS kind, COUNT(*) AS n
        FROM alerts
        WHERE 1=1 {scope_sql}
        GROUP BY COALESCE(violation_type, 'general')
        ORDER BY n DESC
        """,
        tuple(scope_params),
    )
    by_station = db_execute(
        f"""
        SELECT COALESCE(c.location, a.camera, 'Unknown') AS station, COUNT(*) AS n
        FROM alerts a
        LEFT JOIN cameras c ON c.id = a.camera_id
        WHERE 1=1 {scope_sql.replace('user_id', 'a.user_id')}
        GROUP BY COALESCE(c.location, a.camera, 'Unknown')
        ORDER BY n DESC
        LIMIT 12
        """,
        tuple(scope_params),
    )
    by_camera = db_execute(
        f"""
        SELECT COALESCE(camera, 'Unknown') AS camera, COUNT(*) AS n
        FROM alerts
        WHERE 1=1 {scope_sql}
        GROUP BY COALESCE(camera, 'Unknown')
        ORDER BY n DESC
        LIMIT 12
        """,
        tuple(scope_params),
    )
    hours = db_execute(
        f"""
        SELECT CAST(substr(timestamp, 12, 2) AS INTEGER) AS hour, COUNT(*) AS n
        FROM alerts
        WHERE timestamp IS NOT NULL AND length(timestamp) >= 13 {scope_sql}
        GROUP BY CAST(substr(timestamp, 12, 2) AS INTEGER)
        ORDER BY hour
        """,
        tuple(scope_params),
    )
    hour_map = {int(row["hour"]): row["n"] for row in hours if row["hour"] is not None}
    peak_hours = [{"hour": h, "n": hour_map.get(h, 0)} for h in range(24)]
    total = sum(row["n"] for row in by_type) if by_type else 0
    open_n = db_execute(
        f"SELECT COUNT(*) AS n FROM alerts WHERE status != 'RESOLVED' {scope_sql}",
        tuple(scope_params),
        "one",
    )
    open_count = open_n["n"] if open_n else 0
    compliance_series = []
    for row in daily:
        day_n = row["n"] or 0
        # Proxy: fewer breaches that day => higher compliance score.
        score = max(0, 100 - min(100, day_n * 8))
        compliance_series.append({"day": row["day"], "pct": score, "breaches": day_n})
    return {
        "daily": daily,
        "weekly_total": sum(row["n"] for row in daily[-7:]),
        "monthly_total": total,
        "by_type": by_type,
        "by_station": by_station,
        "by_camera": by_camera,
        "peak_hours": peak_hours,
        "compliance_series": compliance_series,
        "open_count": open_count,
        "max_daily": max((row["n"] for row in daily), default=1) or 1,
        "max_hour": max((row["n"] for row in peak_hours), default=1) or 1,
        "max_station": max((row["n"] for row in by_station), default=1) or 1,
    }


def get_global_sop_rules():
    return db_execute("SELECT * FROM sop_rules WHERE station IS NULL ORDER BY id LIMIT 1", fetch="one")


@app.route("/analytics")
@login_required
def analytics_page():
    data = analytics_payload()
    for row in data["by_type"]:
        row["label"] = VIOLATION_LABELS.get(row["kind"], "General" if row["kind"] == "general" else row["kind"])
    return render_template("analytics.html", data=data)


@app.route("/sop-rules", methods=["GET", "POST"])
@admin_required
def sop_rules_page():
    global VIOLATION_STREAK, CLEAR_STREAK, PERSON_CONF, PPE_CONF
    rules = get_global_sop_rules()
    if request.method == "POST":
        required = {key: 1 if request.form.get(meta["rule"]) else 0 for key, meta in PPE_ITEMS.items()}
        try:
            confirm = max(2, min(30, int(request.form.get("violation_confirm_frames") or VIOLATION_STREAK)))
            recovery = max(1, min(20, int(request.form.get("recovery_frames") or CLEAR_STREAK)))
            min_person = float(request.form.get("min_person_conf") or PERSON_CONF)
            min_ppe = float(request.form.get("min_ppe_conf") or PPE_CONF)
        except ValueError:
            flash("Use numeric values for thresholds and frame counts.", "error")
            return redirect(url_for("sop_rules_page"))
        min_person = max(0.1, min(0.95, min_person))
        min_ppe = max(0.1, min(0.95, min_ppe))
        values = (
            required["net_cap"],
            required["gloves"],
            required["apron"],
            required["face_mask"],
            confirm,
            recovery,
            min_person,
            min_ppe,
            now_text(),
        )
        if rules:
            db_execute(
                """
                UPDATE sop_rules
                SET require_net_cap=?, require_gloves=?, require_apron=?, require_face_mask=?,
                    violation_confirm_frames=?, recovery_frames=?, min_person_conf=?, min_ppe_conf=?,
                    updated_at=?
                WHERE id=?
                """,
                (*values, rules["id"]),
                fetch=None,
            )
        else:
            db_execute(
                """
                INSERT INTO sop_rules (
                    station, require_net_cap, require_gloves, require_apron, require_face_mask,
                    violation_confirm_frames, recovery_frames, min_person_conf, min_ppe_conf, updated_at
                ) VALUES (NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                values,
                fetch=None,
            )
        # Apply to the running process: thresholds and which items are required.
        VIOLATION_STREAK = confirm
        CLEAR_STREAK = recovery
        PERSON_CONF = min_person
        PPE_CONF = min_ppe
        for key in PPE_ITEMS:
            SOP_REQUIRED[key] = bool(required[key])
        detectable = ppe_class_map()
        not_configured = [PPE_ITEMS[key]["label"] for key in PPE_ITEMS if required[key] and key not in detectable]
        if not_configured:
            flash(
                "SOP rules updated. Not enforced yet (the loaded PPE model has no class for them): "
                + ", ".join(not_configured)
                + ".",
                "ok",
            )
        else:
            flash("SOP rules updated. Every required item is checked by the loaded PPE model.", "ok")
        return redirect(url_for("sop_rules_page"))
    rules = get_global_sop_rules() or {}
    return render_template("sop_rules.html", rules=rules)


def parse_breach_filters():
    filters = {
        "q": clean(request.args.get("q"), 80),
        "status": clean(request.args.get("status"), 20),
        "violation_type": clean(request.args.get("violation_type"), 40),
        "date_from": clean(request.args.get("date_from"), 12),
        "date_to": clean(request.args.get("date_to"), 12),
        "camera_id": request.args.get("camera_id", type=int),
    }
    if filters["status"] and filters["status"] not in {"NEW", "ACKNOWLEDGED", "RESOLVED"}:
        filters["status"] = ""
    if filters["violation_type"] and filters["violation_type"] not in VIOLATION_LABELS:
        filters["violation_type"] = ""
    return filters


@app.route("/breaches")
@login_required
def breaches_page():
    filters = parse_breach_filters()
    incidents = list_incidents(filters)
    cameras = cameras_for_current_user()
    counts = {
        "total": len(incidents),
        "new": sum(1 for row in incidents if (row.get("status") or "NEW") == "NEW"),
        "acknowledged": sum(1 for row in incidents if row.get("status") == "ACKNOWLEDGED"),
        "resolved": sum(1 for row in incidents if row.get("status") == "RESOLVED"),
    }
    return render_template(
        "breaches.html",
        incidents=incidents,
        filters=filters,
        filter_args=breach_filter_args(filters),
        cameras=cameras,
        counts=counts,
        statuses=("NEW", "ACKNOWLEDGED", "RESOLVED"),
        violation_types=(("", "All types"), *VIOLATION_LABELS.items()),
        type_labels=VIOLATION_LABELS,
    )


@app.route("/breaches/export.csv")
@login_required
def breaches_export():
    filters = parse_breach_filters()
    rows = list_incidents(filters, limit=5000)
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        [
            "id",
            "timestamp",
            "chef",
            "camera",
            "station",
            "violation_type",
            "issue",
            "severity",
            "status",
            "confidence",
            "evidence_path",
        ]
    )
    for row in rows:
        writer.writerow(
            [
                row.get("id"),
                row.get("timestamp"),
                row.get("chef_label") or "",
                row.get("camera") or "",
                row.get("station") or "",
                row.get("violation_type") or "",
                row.get("issue") or "",
                row.get("severity") or "",
                row.get("status") or "",
                row.get("confidence") if row.get("confidence") is not None else "",
                row.get("evidence_path") or "",
            ]
        )
    data = io.BytesIO(buffer.getvalue().encode("utf-8-sig"))
    return send_file(
        data,
        mimetype="text/csv",
        as_attachment=True,
        download_name=f"kitchen_sop_breaches_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
    )


@app.route("/breaches/<int:alert_id>/status", methods=["POST"])
@login_required
def update_breach_status(alert_id):
    alert = get_incident(alert_id)
    if not alert:
        flash("That incident was not found.", "error")
        return redirect(url_for("breaches_page"))
    if not can_access_incident(alert):
        flash("That incident is not on your account.", "error")
        return redirect(url_for("breaches_page"))
    new_status = clean(request.form.get("status"), 20).upper()
    if new_status not in {"NEW", "ACKNOWLEDGED", "RESOLVED"}:
        flash("Choose a valid review status.", "error")
        return redirect(url_for("breaches_page"))
    # Resolving never deletes history — only updates status fields.
    if new_status == "RESOLVED":
        resolved_at = now_text()
        resolved_by = g.user["id"]
    else:
        resolved_at = None
        resolved_by = None
    notes = clean(request.form.get("notes"), 240)
    if not notes:
        notes = alert.get("notes")
    # Keep ownership filled in when possible.
    camera_id = alert.get("camera_id")
    user_id = alert.get("user_id")
    if (camera_id is None or user_id is None) and alert.get("camera"):
        cam = db_execute(
            "SELECT id, user_id FROM cameras WHERE name = ? ORDER BY id DESC LIMIT 1",
            (alert["camera"],),
            "one",
        )
        if cam:
            camera_id = camera_id or cam["id"]
            user_id = user_id or cam["user_id"]
    violation_type = alert.get("violation_type") or infer_violation_type(alert.get("issue"))
    chef_label = alert.get("chef_label") or infer_chef_label(alert.get("issue"))
    db_execute(
        """
        UPDATE alerts
        SET status = ?, resolved_at = ?, resolved_by = ?, notes = ?,
            camera_id = COALESCE(?, camera_id),
            user_id = COALESCE(?, user_id),
            violation_type = COALESCE(?, violation_type),
            chef_label = COALESCE(?, chef_label)
        WHERE id = ?
        """,
        (
            new_status,
            resolved_at,
            resolved_by,
            notes,
            camera_id,
            user_id,
            violation_type,
            chef_label,
            alert_id,
        ),
        fetch=None,
    )
    flash(f"Incident #{alert_id} marked {new_status}.", "ok")
    return redirect(url_for("breaches_page", **breach_filter_args(parse_breach_filters())))


@app.route("/files/<path:rel_path>")
@login_required
def serve_evidence(rel_path):
    """Serve evidence only for incidents the current user can access."""
    rel = rel_path.replace("\\", "/").lstrip("/")
    if ".." in rel.split("/") or not rel.startswith("evidence/"):
        abort(404)
    alert = db_execute(
        "SELECT * FROM alerts WHERE evidence_path = ? OR evidence_path = ?",
        (rel, rel.replace("/", "\\")),
        "one",
    )
    if not can_access_incident(alert):
        abort(404)
    full = (BASE_DIR / rel).resolve()
    try:
        full.relative_to(EVIDENCE_DIR.resolve())
    except ValueError:
        abort(404)
    if not full.is_file():
        abort(404)
    return send_file(full, mimetype="image/jpeg")


@app.route("/account/password", methods=["POST"])
@login_required
def change_password():
    current = request.form.get("current_password") or ""
    new_password = request.form.get("new_password") or ""
    confirm = request.form.get("confirm_password") or ""
    if not check_password_hash(g.user["password_hash"], current):
        flash("The current password is wrong.", "error")
    elif len(new_password) < 6:
        flash("Use at least 6 characters for the new password.", "error")
    elif new_password != confirm:
        flash("The new passwords do not match.", "error")
    else:
        db_execute(
            "UPDATE users SET password_hash = ? WHERE id = ?",
            (generate_password_hash(new_password), g.user["id"]),
            fetch=None,
        )
        flash("Password updated.", "ok")
    return redirect(url_for("account_page"))


@app.route("/account/users", methods=["POST"])
@admin_required
def save_user():
    username = clean(request.form.get("username"), 32)
    display_name = clean(request.form.get("display_name"), 80) or username
    password = request.form.get("password") or ""
    role = request.form.get("role") or "operator"
    if not re.match(r"^[A-Za-z0-9_]{3,32}$", username):
        flash("Usernames use 3 to 32 letters, numbers, or underscores.", "error")
    elif role not in {"admin", "operator"}:
        flash("Choose operator or admin.", "error")
    elif len(password) < 6:
        flash("Use at least 6 characters for the password.", "error")
    elif db_execute("SELECT id FROM users WHERE lower(username) = lower(?)", (username,), "one"):
        flash("That username is already in use.", "error")
    else:
        db_execute(
            """
            INSERT INTO users (username, password_hash, display_name, role, created_at, is_active)
            VALUES (?, ?, ?, ?, ?, 1)
            """,
            (username, generate_password_hash(password), display_name, role, now_text()),
            fetch=None,
        )
        flash(f"{display_name} can sign in as {username}.", "ok")
    return redirect(url_for("account_page"))


@app.route("/account/users/<int:user_id>/toggle", methods=["POST"])
@admin_required
def toggle_user(user_id):
    if user_id == g.user["id"]:
        flash("You cannot deactivate the account you are using.", "error")
        return redirect(url_for("account_page"))
    user = db_execute("SELECT * FROM users WHERE id = ?", (user_id,), "one")
    if not user:
        flash("That person is already gone.", "error")
        return redirect(url_for("account_page"))
    new_state = 0 if int(user.get("is_active", 1) or 0) == 1 else 1
    db_execute("UPDATE users SET is_active = ? WHERE id = ?", (new_state, user_id), fetch=None)
    flash(
        f"{user['username']} is now {'active' if new_state else 'deactivated'}.",
        "ok",
    )
    return redirect(url_for("account_page"))


@app.route("/account/users/<int:user_id>/delete", methods=["POST"])
@admin_required
def delete_user(user_id):
    if user_id == g.user["id"]:
        flash("You cannot remove the account you are using.", "error")
        return redirect(url_for("account_page"))
    user = db_execute("SELECT * FROM users WHERE id = ?", (user_id,), "one")
    if not user:
        flash("That person is already gone.", "error")
        return redirect(url_for("account_page"))
    camera_count = db_execute("SELECT COUNT(*) AS n FROM cameras WHERE user_id = ?", (user_id,), "one")
    if camera_count and camera_count["n"]:
        flash("Move or remove their cameras first.", "error")
        return redirect(url_for("account_page"))
    db_execute("DELETE FROM users WHERE id = ?", (user_id,), fetch=None)
    flash(f"{user['username']} was removed.", "ok")
    return redirect(url_for("account_page"))


# Keep older form posts working if a page was left open.
app.add_url_rule("/settings/cameras", view_func=save_camera, methods=["POST"], endpoint="legacy_save_camera")
app.add_url_rule(
    "/settings/cameras/<int:camera_id>/delete",
    view_func=delete_camera,
    methods=["POST"],
    endpoint="legacy_delete_camera",
)
app.add_url_rule("/settings/cameras/test", view_func=test_camera, methods=["POST"], endpoint="legacy_test_camera")
app.add_url_rule("/settings/password", view_func=change_password, methods=["POST"], endpoint="legacy_change_password")
app.add_url_rule("/settings/users", view_func=save_user, methods=["POST"], endpoint="legacy_save_user")
app.add_url_rule(
    "/settings/users/<int:user_id>/delete",
    view_func=delete_user,
    methods=["POST"],
    endpoint="legacy_delete_user",
)


init_db()

def apply_sop_rules_from_db():
    """Load persisted SOP thresholds into process globals."""
    global VIOLATION_STREAK, CLEAR_STREAK, PERSON_CONF, PPE_CONF
    try:
        rules = db_execute("SELECT * FROM sop_rules WHERE station IS NULL ORDER BY id LIMIT 1", fetch="one")
    except Exception as exc:
        print(f"SOP rules load skipped: {exc}")
        return
    if not rules:
        return
    VIOLATION_STREAK = int(rules.get("violation_confirm_frames") or VIOLATION_STREAK)
    CLEAR_STREAK = int(rules.get("recovery_frames") or CLEAR_STREAK)
    PERSON_CONF = float(rules.get("min_person_conf") or PERSON_CONF)
    PPE_CONF = float(rules.get("min_ppe_conf") or PPE_CONF)
    for key, meta in PPE_ITEMS.items():
        SOP_REQUIRED[key] = bool(rules.get(meta["rule"]))


apply_sop_rules_from_db()


atexit.register(shutdown_engines)
atexit.register(shutdown_frame_hubs)

if __name__ == "__main__":
    host = os.environ.get("FLASK_RUN_HOST") or "127.0.0.1"
    port = int(os.environ.get("FLASK_RUN_PORT") or 5000)
    print(f"Kitchen SOP Compliance is starting at http://{host}:{port}")
    if default_password_active():
        print(f"First sign-in: {DEFAULT_USERNAME} / {DEFAULT_PASSWORD}")
    try:
        app.run(host=host, port=port, debug=False, threaded=True, use_reloader=False)
    finally:
        shutdown_engines()
        shutdown_frame_hubs()

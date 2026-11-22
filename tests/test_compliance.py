"""Simulated CV/compliance tests (no camera hardware required)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import app as sop  # noqa: E402


def test_classify_headwear_only_hairnet():
    assert sop.classify_headwear("Hairnet") == "Net Cap"
    assert sop.classify_headwear("Chef Cap") is None
    assert sop.classify_headwear("Apron") is None
    assert sop.classify_headwear("Glove") is None


def test_compliance_status_transitions():
    assert sop.compliance_status({"confirmed": False}) == "UNKNOWN"
    assert (
        sop.compliance_status(
            {"confirmed": True, "cap_ok": True, "glove_ok": True, "cap_miss": 0, "glove_miss": 0}
        )
        == "COMPLIANT"
    )
    assert (
        sop.compliance_status(
            {"confirmed": True, "cap_ok": False, "glove_ok": True, "cap_miss": 2, "glove_miss": 0}
        )
        == "PENDING"
    )
    assert (
        sop.compliance_status(
            {
                "confirmed": True,
                "cap_ok": False,
                "glove_ok": True,
                "cap_miss": sop.VIOLATION_STREAK,
                "glove_miss": 0,
            }
        )
        == "VIOLATION"
    )


def test_tracker_assigns_independent_chef_ids():
    tracker = sop.LineTracker()
    people = [(10, 10, 80, 220), (200, 10, 270, 220)]
    heads = [{"box": (20, 10, 60, 40), "label": "Net Cap", "conf": 0.9}]
    gloves = [
        {"box": (30, 140, 55, 170), "conf": 0.8},
        {"box": (220, 140, 245, 170), "conf": 0.8},
    ]
    reports = []
    for _ in range(sop.CHEF_CONFIRM_FRAMES + sop.CLEAR_STREAK + 1):
        _, reports = tracker.update(people, heads, gloves, person_confs=[0.9, 0.88])
    ids = sorted(row["id"] for row in reports)
    assert ids == [1, 2]
    by_id = {row["id"]: row for row in reports}
    assert by_id[1]["status"] == "COMPLIANT"
    assert by_id[1]["cap_ok"] is True
    assert by_id[2]["cap_ok"] is False
    assert by_id[2]["status"] == "VIOLATION"


def test_redact_stream_url():
    url = "rtsp://admin:secret123@192.168.1.50:554/stream1"
    redacted = sop.redact_stream_url(url)
    assert "secret123" not in redacted
    assert "••••" in redacted


def test_schema_migrated():
    import sqlite3

    conn = sqlite3.connect(sop.DB_PATH)
    cam_cols = {row[1] for row in conn.execute("PRAGMA table_info(cameras)")}
    alert_cols = {row[1] for row in conn.execute("PRAGMA table_info(alerts)")}
    versions = [row[0] for row in conn.execute("SELECT version FROM schema_version")]
    conn.close()
    assert "health_status" in cam_cols
    assert "detection_paused" in cam_cols
    assert "evidence_path" in alert_cols
    assert "status" in alert_cols
    assert max(versions) >= 3


def test_evidence_snapshot_roundtrip(tmp_path, monkeypatch):
    import numpy as np

    monkeypatch.setattr(sop, "EVIDENCE_DIR", tmp_path / "evidence")
    monkeypatch.setattr(sop, "BASE_DIR", tmp_path)
    camera = {"id": 9, "name": "Test Cam"}
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    rel = sop.save_evidence_snapshot(camera, frame, "missing_gloves")
    assert rel.startswith("evidence/")
    assert (tmp_path / rel).is_file()

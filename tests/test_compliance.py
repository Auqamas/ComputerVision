"""Simulated CV/compliance tests (no camera hardware required).

These exercise the tracking and compliance logic with hand-made boxes. They do
not measure how accurately any YOLO weights detect PPE on real video.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import app as sop  # noqa: E402
import ppe_registry  # noqa: E402


class FakeModel:
    """Stands in for loaded YOLO weights: only the class list matters here."""

    def __init__(self, *names):
        self.names = dict(enumerate(names))


TWO_CLASS = ("Glove", "Hairnet")
FOUR_CLASS = ("mask", "apron", "gloves", "hairnet")


@pytest.fixture
def all_required(monkeypatch):
    monkeypatch.setattr(sop, "SOP_REQUIRED", {key: True for key in sop.PPE_ITEMS})


def use_model(monkeypatch, names, *extra_name_lists):
    """Point the app at one or more fake PPE weight files (primary + auxiliaries)."""
    primary = FakeModel(*names)
    monkeypatch.setattr(sop, "ppe_model", primary)
    entries = [sop._ppe_entry(Path("fake_primary.pt"), primary)]
    for index, extra in enumerate(extra_name_lists):
        fake = FakeModel(*extra)
        entries.append(sop._ppe_entry(Path(f"fake_aux_{index}.pt"), fake))
    monkeypatch.setattr(sop, "ppe_models", entries)


def ppe_state(ok=False, miss=0):
    return {"ok": ok, "miss": miss, "streak": 0, "conf": 0.0, "count": 0}


def full_kit(person):
    """Hairnet, glove, apron and mask boxes placed on one person box."""
    x1, y1, x2, y2 = person
    width, height = x2 - x1, y2 - y1
    return {
        "net_cap": [{"box": (x1 + 10, y1, x2 - 10, y1 + int(0.14 * height)), "label": "Net Cap", "conf": 0.9}],
        "face_mask": [
            {
                "box": (x1 + 20, y1 + int(0.16 * height), x2 - 20, y1 + int(0.26 * height)),
                "label": "Face Mask",
                "conf": 0.85,
            }
        ],
        "apron": [
            {
                "box": (x1 + 5, y1 + int(0.35 * height), x2 - 5, y1 + int(0.9 * height)),
                "label": "Apron",
                "conf": 0.8,
            }
        ],
        "gloves": [
            {
                "box": (x1 + 2, y1 + int(0.6 * height), x1 + 2 + width // 3, y1 + int(0.72 * height)),
                "label": "Gloves",
                "conf": 0.8,
            }
        ],
    }


def merge(*kits):
    merged = {key: [] for key in sop.PPE_ITEMS}
    for kit in kits:
        for key, items in kit.items():
            merged[key].extend(items)
    return merged


def run_frames(tracker, people, detections, frames=None):
    frames = frames or (sop.CHEF_CONFIRM_FRAMES + sop.VIOLATION_STREAK + 2)
    reports = []
    for _ in range(frames):
        _, reports = tracker.update(people, detections, person_confs=[0.9] * len(people))
    return {row["id"]: row for row in reports}


def test_class_names_map_to_sop_items():
    assert ppe_registry.ppe_item_for_class("Hairnet") == "net_cap"
    assert ppe_registry.ppe_item_for_class("Glove") == "gloves"
    assert ppe_registry.ppe_item_for_class("gloves") == "gloves"
    assert ppe_registry.ppe_item_for_class("apron") == "apron"
    assert ppe_registry.ppe_item_for_class("mask") == "face_mask"
    assert ppe_registry.ppe_item_for_class("Face-Mask") == "face_mask"


def test_absence_and_unrelated_classes_are_never_ppe():
    for name in (
        "no_mask",
        "incorrect_mask",
        "no_glove",
        "no_hairnet",
        "NO-Apron",
        "without_mask",
        "Bare Hand",
        "Bare Hair",
    ):
        assert ppe_registry.ppe_item_for_class(name) is None, name
    for name in ("Kitchen-PPE-BBOX", "WorkStation-1", "person", "Chef Cap", ""):
        assert ppe_registry.ppe_item_for_class(name) is None, name


def test_absence_classes_map_to_the_item_they_negate():
    assert ppe_registry.absence_item_for_class("Bare Hand") == "gloves"
    assert ppe_registry.absence_item_for_class("Bare Hair") == "net_cap"
    assert ppe_registry.absence_item_for_class("no_mask") == "face_mask"
    assert ppe_registry.absence_item_for_class("NO-Apron") == "apron"
    assert ppe_registry.absence_item_for_class("Glove") is None
    assert ppe_registry.absence_item_for_class("person") is None
    mapping = ppe_registry.map_absence_classes(["Bare Hand", "Hairnet", "Glove", "Bare Hair"])
    assert mapping == {"gloves": "Bare Hand", "net_cap": "Bare Hair"}


def test_classify_headwear_only_hairnet():
    assert sop.classify_headwear("Hairnet") == "Net Cap"
    assert sop.classify_headwear("Chef Cap") is None
    assert sop.classify_headwear("Apron") is None
    assert sop.classify_headwear("Glove") is None


def test_capabilities_follow_the_loaded_model(monkeypatch, all_required):
    use_model(monkeypatch, TWO_CLASS)
    caps = sop.ppe_capabilities()
    assert sop.active_ppe_items() == ["net_cap", "gloves"]
    assert caps["net_cap"]["enforced"] and caps["gloves"]["enforced"]
    # Required by the SOP but absent from the weights: not configured, not enforced.
    assert caps["apron"]["required"] and not caps["apron"]["supported"] and not caps["apron"]["enforced"]
    assert not caps["face_mask"]["supported"] and not caps["face_mask"]["enforced"]

    use_model(monkeypatch, FOUR_CLASS)
    assert sop.active_ppe_items() == ["net_cap", "gloves", "apron", "face_mask"]
    assert sop.ppe_capabilities()["apron"]["model_class"] == "apron"

    monkeypatch.setattr(sop, "ppe_model", None)
    monkeypatch.setattr(sop, "ppe_models", [])
    assert sop.active_ppe_items() == []


def test_multi_model_covers_all_four_sop_items(monkeypatch, all_required):
    """Primary gloves/hairnet + apron aux + mask aux → all four items enforceable."""
    use_model(
        monkeypatch,
        ("Bare Hand", "Hairnet", "Glove", "Bare Hair"),
        ("apron", "no_apron"),
        ("Gloves", "Mask", "NO-Gloves", "NO-Mask", "Person"),
    )
    assert sop.active_ppe_items() == ["net_cap", "gloves", "apron", "face_mask"]
    caps = sop.ppe_capabilities()
    assert caps["apron"]["model_class"] == "apron"
    assert caps["apron"]["model_file"] == "fake_aux_0.pt"
    assert caps["face_mask"]["model_class"] == "Mask"
    assert caps["face_mask"]["model_file"] == "fake_aux_1.pt"
    assert sop.ppe_absence_map()["gloves"] in ("Bare Hand", "NO-Gloves")
    assert sop.ppe_absence_map()["apron"] == "no_apron"
    assert sop.ppe_absence_map()["face_mask"] == "NO-Mask"
    safety_entry = sop.ppe_models[2]
    selected_names = {safety_entry["model"].names[index] for index in safety_entry["class_ids"]}
    assert selected_names == {"Gloves", "Mask", "NO-Gloves", "NO-Mask"}
    assert "Person" not in selected_names
    info = sop.ppe_model_info()
    assert info["loaded"]
    assert len(info["files"]) == 3
    assert "apron" in info["sop_items"] and "face_mask" in info["sop_items"]
    assert info["classes"] == ["Hairnet", "Glove", "apron", "Mask"]


def test_sop_rule_switch_disables_enforcement(monkeypatch, all_required):
    use_model(monkeypatch, FOUR_CLASS)
    monkeypatch.setitem(sop.SOP_REQUIRED, "face_mask", False)
    assert sop.active_ppe_items() == ["net_cap", "gloves", "apron"]
    assert sop.ppe_capabilities()["face_mask"]["supported"] is True
    assert sop.ppe_capabilities()["face_mask"]["enforced"] is False


def test_compliance_status_transitions():
    active = ["net_cap", "gloves", "apron", "face_mask"]
    all_ok = {key: ppe_state(ok=True) for key in active}
    assert sop.compliance_status({"confirmed": False, "ppe": all_ok}, active) == "UNKNOWN"
    assert sop.compliance_status({"confirmed": True, "ppe": all_ok}, active) == "COMPLIANT"

    pending = dict(all_ok, apron=ppe_state(ok=False, miss=2))
    assert sop.compliance_status({"confirmed": True, "ppe": pending}, active) == "PENDING"

    violating = dict(all_ok, apron=ppe_state(ok=False, miss=sop.VIOLATION_STREAK))
    assert sop.compliance_status({"confirmed": True, "ppe": violating}, active) == "VIOLATION"
    # The same track is compliant when apron is not an enforced item.
    assert sop.compliance_status({"confirmed": True, "ppe": violating}, ["net_cap", "gloves"]) == "COMPLIANT"
    # Nothing enforceable must never read as COMPLIANT.
    assert sop.compliance_status({"confirmed": True, "ppe": all_ok}, []) == "UNKNOWN"


def test_tracker_assigns_independent_chef_ids(monkeypatch, all_required):
    use_model(monkeypatch, TWO_CLASS)
    tracker = sop.LineTracker()
    people = [(10, 10, 80, 220), (200, 10, 270, 220)]
    detections = {
        "net_cap": [{"box": (20, 10, 60, 40), "label": "Net Cap", "conf": 0.9}],
        "gloves": [
            {"box": (30, 140, 55, 170), "conf": 0.8},
            {"box": (220, 140, 245, 170), "conf": 0.8},
        ],
    }
    by_id = run_frames(tracker, people, detections)
    assert sorted(by_id) == [1, 2]
    assert by_id[1]["status"] == "COMPLIANT"
    assert by_id[1]["missing"] == []
    assert by_id[2]["status"] == "VIOLATION"
    assert by_id[2]["missing"] == ["net_cap"]
    assert by_id[2]["items"] == {"net_cap": False, "gloves": True}


def test_four_item_model_checks_every_item(monkeypatch, all_required):
    use_model(monkeypatch, FOUR_CLASS)
    people = [(10, 10, 110, 310), (300, 10, 400, 310)]
    kit_one = full_kit(people[0])
    kit_two = full_kit(people[1])
    kit_two["apron"] = []
    kit_two["face_mask"] = []
    tracker = sop.LineTracker()
    by_id = run_frames(tracker, people, merge(kit_one, kit_two))
    assert by_id[1]["status"] == "COMPLIANT"
    assert by_id[1]["items"] == {"net_cap": True, "gloves": True, "apron": True, "face_mask": True}
    assert by_id[2]["status"] == "VIOLATION"
    assert by_id[2]["missing"] == ["apron", "face_mask"]


def test_ppe_is_not_shared_between_chefs(monkeypatch, all_required):
    """Chef 1's apron and mask must not make chef 2 compliant."""
    use_model(monkeypatch, FOUR_CLASS)
    people = [(10, 10, 110, 310), (140, 10, 240, 310)]
    kit_two = {key: [] for key in sop.PPE_ITEMS}
    by_id = run_frames(sop.LineTracker(), people, merge(full_kit(people[0]), kit_two))
    assert by_id[1]["status"] == "COMPLIANT"
    assert by_id[2]["status"] == "VIOLATION"
    assert by_id[2]["missing"] == ["net_cap", "gloves", "apron", "face_mask"]


def test_unsupported_item_is_never_reported_missing(monkeypatch, all_required):
    """With 2-class weights, apron and mask are required but cannot be judged."""
    use_model(monkeypatch, TWO_CLASS)
    people = [(10, 10, 110, 310)]
    kit = full_kit(people[0])
    kit["apron"] = []
    kit["face_mask"] = []
    by_id = run_frames(sop.LineTracker(), people, kit)
    assert by_id[1]["status"] == "COMPLIANT"
    assert set(by_id[1]["items"]) == {"net_cap", "gloves"}
    assert by_id[1]["missing"] == []


def test_no_enforceable_items_is_unknown_not_compliant(monkeypatch, all_required):
    monkeypatch.setattr(sop, "ppe_model", None)
    monkeypatch.setattr(sop, "ppe_models", [])
    people = [(10, 10, 110, 310)]
    by_id = run_frames(sop.LineTracker(), people, full_kit(people[0]))
    assert by_id[1]["status"] == "UNKNOWN"
    assert by_id[1]["missing"] == []


def test_violation_then_recovery(monkeypatch, all_required):
    use_model(monkeypatch, FOUR_CLASS)
    people = [(10, 10, 110, 310)]
    tracker = sop.LineTracker()
    kit = full_kit(people[0])
    without_apron = dict(kit, apron=[])
    assert run_frames(tracker, people, without_apron)[1]["missing"] == ["apron"]
    # Upgrade during hold needs a short confirmed streak, not a single frame.
    recovered = run_frames(tracker, people, kit, frames=sop.CLEAR_STREAK + 1)
    assert recovered[1]["status"] == "COMPLIANT"


def test_sticky_ppe_holds_brief_misses(monkeypatch, all_required):
    """Once gloves are saved YES, a few missed frames inside the 3s window stay YES."""
    use_model(monkeypatch, TWO_CLASS)
    clock = {"t": 1_000.0}
    monkeypatch.setattr(sop.time, "time", lambda: clock["t"])
    people = [(10, 10, 110, 310)]
    kit = full_kit(people[0])
    tracker = sop.LineTracker()
    by_id = run_frames(tracker, people, kit)
    assert by_id[1]["status"] == "COMPLIANT"
    assert by_id[1]["items"]["gloves"] is True
    assert by_id[1]["ppe_locked"] is True
    chef_id = by_id[1]["id"]

    without_gloves = dict(kit, gloves=[])
    clock["t"] += 0.5
    held = run_frames(tracker, people, without_gloves, frames=3)
    assert held[1]["id"] == chef_id
    assert held[1]["items"]["gloves"] is True
    assert held[1]["status"] == "COMPLIANT"
    assert "gloves" not in held[1]["missing"]


def test_sticky_ppe_clears_false_gloves_while_holding(monkeypatch, all_required):
    """Bare hands for a sustained streak must clear a stuck Gloves: YES before 3s."""
    use_model(monkeypatch, TWO_CLASS)
    clock = {"t": 1_500.0}
    monkeypatch.setattr(sop.time, "time", lambda: clock["t"])
    people = [(10, 10, 110, 310)]
    kit = full_kit(people[0])
    tracker = sop.LineTracker()
    by_id = run_frames(tracker, people, kit)
    assert by_id[1]["items"]["gloves"] is True

    without_gloves = dict(kit, gloves=[])
    clock["t"] += 0.2
    cleared = run_frames(tracker, people, without_gloves, frames=sop.VIOLATION_STREAK + 1)
    assert cleared[1]["items"]["gloves"] is False
    assert "gloves" in cleared[1]["missing"]
    assert cleared[1]["status"] == "VIOLATION"


def test_sticky_ppe_rechecks_after_3s(monkeypatch, all_required):
    use_model(monkeypatch, TWO_CLASS)
    clock = {"t": 2_000.0}
    monkeypatch.setattr(sop.time, "time", lambda: clock["t"])
    people = [(10, 10, 110, 310)]
    kit = full_kit(people[0])
    tracker = sop.LineTracker()
    by_id = run_frames(tracker, people, kit)
    assert by_id[1]["items"]["gloves"] is True
    chef_id = by_id[1]["id"]

    without_gloves = dict(kit, gloves=[])
    clock["t"] += sop.PPE_RECHECK_SECONDS + 0.1
    cleared = run_frames(tracker, people, without_gloves, frames=sop.PPE_RECHECK_FRAMES + 2)
    assert cleared[1]["id"] == chef_id
    assert cleared[1]["items"]["gloves"] is False
    assert "gloves" in cleared[1]["missing"]
    assert cleared[1]["status"] == "VIOLATION"


def test_bare_hand_evidence_blocks_false_glove_yes(monkeypatch, all_required):
    """A Bare Hand box on the same frame outranks a stray Glove box."""
    use_model(monkeypatch, TWO_CLASS)
    people = [(10, 10, 110, 310)]
    kit = full_kit(people[0])
    bare = {"gloves": [{"box": (30, 190, 70, 230), "label": "Bare Hand", "conf": 0.8}]}
    tracker = sop.LineTracker()
    reports = []
    for _ in range(sop.CHEF_CONFIRM_FRAMES + sop.VIOLATION_STREAK + 2):
        drawings, reports = tracker.update(people, kit, person_confs=[0.9], negatives=bare)
    by_id = {row["id"]: row for row in reports}
    assert by_id[1]["items"]["gloves"] is False
    assert "gloves" in by_id[1]["missing"]
    assert by_id[1]["items"]["net_cap"] is True
    assert not any(d["kind"] == "bare" for d in drawings)


def test_bare_hand_clears_saved_gloves_faster_than_plain_misses(monkeypatch, all_required):
    use_model(monkeypatch, TWO_CLASS)
    clock = {"t": 3_000.0}
    monkeypatch.setattr(sop.time, "time", lambda: clock["t"])
    people = [(10, 10, 110, 310)]
    kit = full_kit(people[0])
    tracker = sop.LineTracker()
    assert run_frames(tracker, people, kit)[1]["items"]["gloves"] is True

    without_gloves = dict(kit, gloves=[])
    bare = {"gloves": [{"box": (30, 190, 70, 230), "label": "Bare Hand", "conf": 0.8}]}
    clock["t"] += 0.2
    frames_needed = sop.VIOLATION_STREAK // 2 + 1
    reports = []
    for _ in range(frames_needed):
        _, reports = tracker.update(people, without_gloves, person_confs=[0.9], negatives=bare)
    by_id = {row["id"]: row for row in reports}
    assert by_id[1]["items"]["gloves"] is False


def test_live_summary_counts_match_reports(monkeypatch, all_required):
    use_model(monkeypatch, TWO_CLASS)
    people = [(10, 10, 110, 310), (300, 10, 400, 310)]
    kit_one = full_kit(people[0])
    kit_two = {key: [] for key in sop.PPE_ITEMS}
    tracker = sop.LineTracker()
    detections = merge(kit_one, kit_two)
    reports = []
    for _ in range(sop.CHEF_CONFIRM_FRAMES + sop.VIOLATION_STREAK + 2):
        _, reports = tracker.update(people, detections, person_confs=[0.9, 0.9])
    # Even if an older caller supplies object boxes, the wearable-only API
    # intentionally ignores them.
    objects = {"knife": [{"box": (0, 0, 10, 10), "conf": 0.5}], "bowl": []}
    summary = sop.build_live_summary(7, reports, detections, {}, objects, sop.active_ppe_items(), {"latency_ms": 12.0})
    assert summary["camera_id"] == 7
    assert summary["chefs"] == {"total": 2, "compliant": 1, "pending": 0, "violation": 1}
    assert summary["items"]["gloves"]["enforced"] is True
    assert summary["items"]["gloves"]["worn"] == 1
    assert summary["items"]["gloves"]["missing"] == 1
    assert summary["items"]["gloves"]["icon"] == "gloves"
    assert summary["items"]["apron"]["enforced"] is False
    assert summary["objects"] == []
    assert [p["status"] for p in summary["people"]] == ["COMPLIANT", "VIOLATION"]
    assert summary["detector"]["latency_ms"] == 12.0


def test_live_api_requires_login_and_reports_state(monkeypatch):
    client = sop.app.test_client()
    response = client.get("/api/cameras/1/live")
    assert response.status_code in (302, 401)


def test_chef_id_survives_brief_disappearance(monkeypatch, all_required):
    use_model(monkeypatch, TWO_CLASS)
    people = [(10, 10, 110, 310)]
    kit = full_kit(people[0])
    tracker = sop.LineTracker()
    by_id = run_frames(tracker, people, kit)
    chef_id = by_id[1]["id"]
    for _ in range(30):
        tracker.update([], {}, person_confs=[])
    assert any(track["id"] == chef_id for track in tracker.tracks)
    back = run_frames(tracker, people, kit, frames=3)
    assert back[1]["id"] == chef_id


def test_empty_room_shows_no_ghost_chefs(monkeypatch, all_required):
    """The box disappears immediately, but the ID is remembered internally."""
    use_model(monkeypatch, TWO_CLASS)
    clock = {"t": 5_000.0}
    monkeypatch.setattr(sop.time, "time", lambda: clock["t"])
    people = [(10, 10, 110, 310)]
    tracker = sop.LineTracker()
    assert run_frames(tracker, people, full_kit(people[0]))
    clock["t"] += 0.1
    drawings, reports = tracker.update([], {}, person_confs=[])
    assert reports == []
    assert not any(d["kind"] == "person" for d in drawings)
    # Still remembered internally until TRACK_KEEP_SECONDS.
    assert len(tracker.tracks) == 1
    clock["t"] += sop.TRACK_KEEP_SECONDS
    tracker.update([], {}, person_confs=[])
    assert tracker.tracks == []
    finished = tracker.drain_finished()
    assert len(finished) == 1 and finished[0]["uid"]


def test_recheck_respects_admin_frame_thresholds(monkeypatch, all_required):
    use_model(monkeypatch, TWO_CLASS)
    monkeypatch.setattr(sop, "CLEAR_STREAK", 8)
    monkeypatch.setattr(sop, "VIOLATION_STREAK", 9)
    clock = {"t": 1_000.0}
    monkeypatch.setattr(sop.time, "time", lambda: clock["t"])
    people = [(10, 10, 110, 310)]
    kit = full_kit(people[0])
    tracker = sop.LineTracker()
    absent = dict(kit, gloves=[])
    assert run_frames(tracker, people, kit)[1]["status"] == "COMPLIANT"
    clock["t"] += sop.PPE_RECHECK_SECONDS + 0.1
    assert run_frames(tracker, people, absent, frames=8)[1]["status"] == "COMPLIANT"
    assert run_frames(tracker, people, absent, frames=1)[1]["status"] == "VIOLATION"
    clock["t"] += sop.PPE_RECHECK_SECONDS + 0.1
    assert run_frames(tracker, people, kit, frames=8)[1]["status"] == "COMPLIANT"


def test_new_policy_requires_new_ppe_evidence(monkeypatch, all_required):
    use_model(monkeypatch, TWO_CLASS)
    monkeypatch.setitem(sop.SOP_REQUIRED, "gloves", False)
    people = [(10, 10, 110, 310)]
    kit = full_kit(people[0])
    tracker = sop.LineTracker()
    assert run_frames(tracker, people, kit)[1]["status"] == "COMPLIANT"
    monkeypatch.setitem(sop.SOP_REQUIRED, "gloves", True)
    first = run_frames(tracker, people, kit, frames=1)[1]
    assert first["status"] == "PENDING" and not first["missing"]
    assert run_frames(tracker, people, kit)[1]["status"] == "COMPLIANT"


def test_reappearing_after_track_expiry_gets_new_id(monkeypatch, all_required):
    use_model(monkeypatch, TWO_CLASS)
    clock = {"t": 1_000.0}
    monkeypatch.setattr(sop.time, "time", lambda: clock["t"])
    people = [(10, 10, 110, 310)]
    tracker = sop.LineTracker()
    assert run_frames(tracker, people, full_kit(people[0]))[1]["status"] == "COMPLIANT"
    clock["t"] += sop.TRACK_KEEP_SECONDS + 0.1
    assert list(run_frames(tracker, people, full_kit(people[0]))) == [2]
    assert [row["id"] for row in tracker.drain_finished()] == [1]


def test_auxiliary_uses_only_unclaimed_ppe_classes():
    auxiliary = FakeModel("Mask", "NO-Mask", "Gloves", "NO-Gloves", "Vest")
    entry = sop._ppe_entry(Path("aux.pt"), auxiliary, exclude_items={"gloves": "Glove"})
    assert entry["class_ids"] == [0, 1]
    assert entry["items"] == {"face_mask": "Mask"}
    assert entry["absences"] == {"face_mask": "NO-Mask"}


@pytest.mark.parametrize("pause_during_inference", [False, True])
def test_detector_processes_only_new_captures(monkeypatch, all_required, pause_during_inference):
    import numpy as np

    use_model(monkeypatch, TWO_CLASS)
    camera = {"id": 42, "enabled": True}
    engine = sop.DetectionEngine(camera["id"])
    hub = sop.FrameHub(0)
    hub.frame = np.zeros((32, 32, 3), dtype=np.uint8)
    hub.frame_sequence = 1
    hub.captured_at = 10.0
    clock = {"t": 10.0}
    monkeypatch.setattr(sop.time, "monotonic", lambda: clock["t"])
    monkeypatch.setattr(sop.time, "sleep", lambda _: None)
    monkeypatch.setattr(sop, "person_model", object())
    monkeypatch.setattr(sop, "get_camera", lambda _: camera)
    monkeypatch.setattr(sop, "build_source", lambda _: (0, None))
    monkeypatch.setattr(sop, "acquire_hub", lambda _: hub)
    monkeypatch.setattr(sop, "release_hub", lambda _: None)
    monkeypatch.setattr(sop, "save_chef_sessions", lambda *args, **kwargs: None)
    checks = iter([True] * 4 + [False])
    calls = []
    alerts = []

    def detect(frame):
        calls.append(frame)
        if pause_during_inference:
            camera["detection_paused"] = True
        return {"people": [], "person_confs": [], "detections": {}, "negatives": {}, "objects": {}}

    monkeypatch.setattr(engine, "_should_run", lambda: next(checks))
    monkeypatch.setattr(engine, "_log_alerts", lambda *args: alerts.append(args))
    monkeypatch.setattr(sop, "raw_detect", detect)
    engine._loop()
    assert len(calls) == 1
    assert len(alerts) == (0 if pause_during_inference else 1)
    assert hub.latest_sample(after=1) == (1, None)
    clock["t"] += sop.FRAME_STALE_SECONDS + 0.1
    assert hub.latest_sample() == (None, None)
    assert engine.live_summary()["available"] is False


def test_new_chef_alert_is_not_suppressed_by_previous_chef(monkeypatch):
    import numpy as np

    engine = sop.DetectionEngine(42)
    engine.tracker.tracks = [{"uid": "first"}, {"uid": "second"}]
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    alerts = []
    monkeypatch.setattr(sop, "draw_overlay", lambda frame, *_: frame)
    monkeypatch.setattr(sop, "record_violation", lambda *args, **kw: alerts.append(kw["chef_label"]))
    first = {"uid": "first", "label": "Chef 1", "status": "VIOLATION", "missing": ["gloves"]}
    second = dict(first, uid="second", label="Chef 2")
    engine._log_alerts({}, frame, [], [first], {}, 100)
    engine._log_alerts({}, frame, [], [first, second], {}, 101)
    engine._log_alerts({}, frame, [], [first, second], {}, 102)
    assert alerts == ["Chef 1", "Chef 2"]


def test_unconfirmed_noise_box_is_dropped_fast(monkeypatch, all_required):
    use_model(monkeypatch, TWO_CLASS)
    tracker = sop.LineTracker()
    tracker.update([(10, 10, 110, 310)], {}, person_confs=[0.9])
    for _ in range(sop.TRACK_MISS_UNCONFIRMED + 1):
        tracker.update([], {}, person_confs=[])
    assert tracker.tracks == []
    assert tracker.drain_finished() == []


def test_new_chef_shows_checking_until_first_result(monkeypatch, all_required):
    use_model(monkeypatch, TWO_CLASS)
    people = [(10, 10, 110, 310)]
    tracker = sop.LineTracker()
    no_kit = {key: [] for key in sop.PPE_ITEMS}
    reports = []
    drawings = []
    for _ in range(sop.CHEF_CONFIRM_FRAMES):
        drawings, reports = tracker.update(people, no_kit, person_confs=[0.9])
    assert reports[0]["status"] == "PENDING"
    assert reports[0]["missing"] == []
    person_lines = next(d["lines"] for d in drawings if d["kind"] == "person")
    assert person_lines == ["Chef 1 - checking..."]
    for _ in range(sop.VIOLATION_STREAK + 1):
        drawings, reports = tracker.update(people, no_kit, person_confs=[0.9])
    assert reports[0]["status"] == "VIOLATION"


def test_overlay_text_is_ascii_without_internal_lines(monkeypatch, all_required):
    use_model(monkeypatch, TWO_CLASS)
    people = [(10, 10, 110, 310)]
    tracker = sop.LineTracker()
    drawings = []
    for _ in range(sop.CHEF_CONFIRM_FRAMES + sop.VIOLATION_STREAK + 2):
        drawings, _ = tracker.update(people, full_kit(people[0]), person_confs=[0.9])
    lines = next(d["lines"] for d in drawings if d["kind"] == "person")
    assert all(line.isascii() for line in lines)
    assert not any(line.startswith(("Next check", "Person ")) for line in lines)


def test_chef_sessions_are_saved(tmp_path, monkeypatch, all_required):
    import sqlite3

    db = tmp_path / "s.db"
    monkeypatch.setattr(sop, "DB_PATH", db)
    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row
    sop.migrate_db(conn)
    conn.commit()
    conn.close()
    use_model(monkeypatch, TWO_CLASS)
    people = [(10, 10, 110, 310)]
    tracker = sop.LineTracker()
    run_frames(tracker, people, full_kit(people[0]))
    camera = {"id": 3, "user_id": 1}
    sop.save_chef_sessions(camera, tracker.tracks, ended=False)
    sop.save_chef_sessions(camera, tracker.close_all(), ended=True)
    conn = sqlite3.connect(db)
    rows = conn.execute("SELECT camera_id, chef_label, ended, worst_status, items_json FROM chef_sessions").fetchall()
    conn.close()
    assert len(rows) == 1
    camera_id, label, ended, worst, items = rows[0]
    assert (camera_id, label, ended, worst) == (3, "Chef 1", 1, "COMPLIANT")
    assert '"gloves"' in items


def test_overlay_draws_for_four_items(monkeypatch, all_required):
    import numpy as np

    use_model(monkeypatch, FOUR_CLASS)
    people = [(60, 60, 220, 460)]
    tracker = sop.LineTracker()
    drawings, reports = [], []
    for _ in range(sop.CHEF_CONFIRM_FRAMES + sop.VIOLATION_STREAK + 2):
        drawings, reports = tracker.update(people, dict(full_kit(people[0]), apron=[]), person_confs=[0.9])
    frame = np.zeros((540, 960, 3), dtype=np.uint8)
    out = sop.draw_overlay(frame, drawings, reports)
    assert out.shape == (540, 960, 3)
    assert out.any()
    person_lines = next(d["lines"] for d in drawings if d["kind"] == "person")
    assert any("Apron: NO" in line for line in person_lines)
    assert any("Face Mask: YES" in line for line in person_lines)


def test_violation_type_inferred_from_issue_text():
    assert sop.infer_violation_type("Chef 1: missing gloves") == "missing_gloves"
    assert sop.infer_violation_type("Chef 2: missing apron") == "missing_apron"
    assert sop.infer_violation_type("Chef 2: missing face mask") == "missing_face_mask"
    assert sop.infer_violation_type("Chef 3: missing Net Cap (Hairnet)") == "missing_net_cap"
    assert sop.infer_violation_type("something else") is None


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
    rule_cols = {row[1] for row in conn.execute("PRAGMA table_info(sop_rules)")}
    versions = [row[0] for row in conn.execute("SELECT version FROM schema_version")]
    tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    conn.close()
    assert "health_status" in cam_cols
    assert "detection_paused" in cam_cols
    assert "evidence_path" in alert_cols
    assert "status" in alert_cols
    assert {"require_net_cap", "require_gloves", "require_apron", "require_face_mask"} <= rule_cols
    assert max(versions) >= 7
    assert "chef_sessions" in tables


def test_evidence_snapshot_roundtrip(tmp_path, monkeypatch):
    import numpy as np

    monkeypatch.setattr(sop, "EVIDENCE_DIR", tmp_path / "evidence")
    monkeypatch.setattr(sop, "BASE_DIR", tmp_path)
    camera = {"id": 9, "name": "Test Cam"}
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    rel = sop.save_evidence_snapshot(camera, frame, "missing_apron")
    assert rel.startswith("evidence/")
    assert (tmp_path / rel).is_file()


def test_resolve_ppe_aux_paths_prefers_trained_mask_model(tmp_path, monkeypatch):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    apron = models_dir / "hf_apron_best.pt"
    trained_mask = models_dir / "kitchen_sop_mask.pt"
    fallback_mask = models_dir / "hf_safetyvision_v2_best.pt"
    apron.write_bytes(b"a")
    fallback_mask.write_bytes(b"f")

    monkeypatch.setattr(sop, "BASE_DIR", tmp_path)
    monkeypatch.delenv("PPE_AUX_MODELS", raising=False)

    # Without trained mask weights, falls back to hf_safetyvision_v2_best.pt
    paths = sop.resolve_ppe_aux_paths({0: "Hairnet", 1: "Glove"})
    assert paths == [apron, fallback_mask]

    # Once models/kitchen_sop_mask.pt exists, it takes priority over the fallback
    trained_mask.write_bytes(b"t")
    paths = sop.resolve_ppe_aux_paths({0: "Hairnet", 1: "Glove"})
    assert paths == [apron, trained_mask]


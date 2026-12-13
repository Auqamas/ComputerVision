"""Verify the submission without opening a camera or writing to real app data."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="Image with a clearly visible person; defaults to a YOLO sample.")
    args = parser.parse_args()

    import cv2
    from ultralytics.utils import ASSETS

    with TemporaryDirectory(prefix="kitchen-sop-verify-") as data_dir:
        os.environ["KITCHEN_SOP_DATA_DIR"] = data_dir
        os.environ["KITCHEN_SOP_ADMIN_USER"] = "demo_check"
        os.environ["KITCHEN_SOP_ADMIN_PASSWORD"] = "local-verification-only"
        os.environ["SESSION_COOKIE_SECURE"] = "0"
        import app as sop

        require(sop.person_model is not None, "Person model did not load.")
        require(set(sop.ppe_class_map()) == set(sop.PPE_ITEMS), "Not all four PPE classes are available.")
        for key, label in sop.PPE_ITEMS.items():
            print(f"{label['label']}: {sop.ppe_item_sources()[key]}")

        client = sop.app.test_client()
        require(client.get("/").status_code == 302, "Dashboard did not require a login.")
        require(client.get("/login").status_code == 200, "Login page failed.")

        def post(path, **fields):
            with client.session_transaction() as session:
                token = session["_csrf_token"]
            return client.post(path, data=dict(fields, csrf_token=token))

        require(post("/login", username=sop.DEFAULT_USERNAME, password=sop.DEFAULT_PASSWORD).status_code == 302,
                "Could not log in with the fresh database.")
        for page in ("/", "/monitor", "/cameras", "/breaches", "/breaches/export.csv", "/analytics", "/sop-rules", "/account"):
            require(client.get(page).status_code == 200, f"Could not render {page}.")
        require(post("/cameras/save", name="Verification camera", location="Prep station",
                     connection_type="webcam", device_index="0", enabled="1").status_code == 302,
                "Could not save the test camera.")
        camera_id = sop.db_execute("SELECT id FROM cameras WHERE name = ?", ("Verification camera",), "one")["id"]
        require(client.get(f"/cameras/{camera_id}").status_code == 200, "Camera detail did not render.")
        live_path = f"/api/cameras/{camera_id}/live"
        require(client.get(live_path).json["available"] is False, "Unstarted camera returned a result.")
        require(post(f"/cameras/{camera_id}/detection").status_code == 302, "Pause detection failed.")
        require(client.get(live_path).json["detector"]["paused"], "Camera did not report paused.")
        require(post(f"/cameras/{camera_id}/detection").status_code == 302, "Resume detection failed.")
        require(client.get(live_path).json["available"] is False, "Resumed camera reported stale data.")
        print("Fresh database, login, pages, camera setup, and pause/resume OK.")

        image = args.image or ASSETS / "bus.jpg"
        frame = cv2.imread(str(image))
        require(frame is not None, f"Could not read {image}.")
        started = perf_counter()
        found = sop.raw_detect(sop.fit_width(frame))
        require(found["people"], "No usable person box. Try an image with a person clearly visible.")
        print(f"Real CPU inference OK: {len(found['people'])} person box(es), {perf_counter() - started:.2f} s (first pass).")
        print("This is an inference smoke test, not a PPE accuracy measurement.")


if __name__ == "__main__":
    main()

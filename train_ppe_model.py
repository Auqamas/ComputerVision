"""Train the Kitchen SOP PPE detector (hairnet, gloves, apron, face mask).

Typical use (PowerShell):

    # 1) Roboflow Universe dataset, key read from the environment (never from the command line)
    $env:ROBOFLOW_API_KEY = "<your key>"
    python train_ppe_model.py --roboflow sahanaworkspace/kitchen_ppe-zwcwd/1

    # 2) A ZIP exported from Roboflow in the browser ("YOLOv8" format)
    python train_ppe_model.py --zip D:\\Downloads\\kitchen_ppe.zip

    # 3) A dataset that is already unpacked
    python train_ppe_model.py --data D:\\datasets\\kitchen_ppe\\data.yaml

The script never touches yolov8n.pt or noheadcapmissingdataset.pt. When training
finishes it validates best.pt and, if it passes --min-map50, copies it to
models/kitchen_sop_ppe.pt (an existing file there is renamed, not overwritten)
together with models/kitchen_sop_ppe.json, which the web app shows on the SOP
rules page. Restart the app afterwards so it loads the new weights.
"""

import argparse
import csv
import json
import os
import shutil
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime
from pathlib import Path

import yaml

from ppe_registry import PPE_ITEMS, map_model_classes

BASE_DIR = Path(__file__).resolve().parent
DATASETS_DIR = BASE_DIR / "datasets"
RUNS_DIR = BASE_DIR / "runs" / "ppe_train"
BASE_WEIGHTS = BASE_DIR / "yolov8n.pt"
DEFAULT_OUTPUT = BASE_DIR / "models" / "kitchen_sop_ppe.pt"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def fail(message):
    print(f"ERROR: {message}")
    sys.exit(1)


def parse_args():
    parser = argparse.ArgumentParser(description="Train the Kitchen SOP PPE detector.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--data", help="Path to an existing YOLO data.yaml")
    source.add_argument("--zip", help="Path to a YOLOv8-format dataset ZIP (Roboflow browser export)")
    source.add_argument(
        "--roboflow",
        help="Roboflow Universe dataset as workspace/project/version. Needs ROBOFLOW_API_KEY in the environment.",
    )
    source.add_argument(
        "--hf-face-mask",
        action="store_true",
        help="Download the public Hugging Face face-mask dataset (hmnshudhmn24/face-mask-detection, no API key needed).",
    )
    parser.add_argument(
        "--base",
        default=str(BASE_WEIGHTS),
        help="Starting checkpoint for transfer learning (defaults to yolov8n.pt).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue an interrupted run with the same --project/--name. Add the dataset source again "
        "if the dataset folder was lost.",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--patience", type=int, default=10, help="Stop early after this many epochs without improvement")
    parser.add_argument(
        "--fraction",
        type=float,
        default=1.0,
        help="Share of the training images to use (0-1). Lower it to make CPU training finish sooner.",
    )
    parser.add_argument("--device", default="auto", help="auto, cpu, or a CUDA index such as 0")
    parser.add_argument("--name", default="kitchen_sop_ppe", help="Run folder name under runs/ppe_train")
    parser.add_argument("--project", default=str(RUNS_DIR), help="Folder that holds training runs")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Where the finished weights are installed")
    parser.add_argument(
        "--min-map50",
        type=float,
        default=0.5,
        help="Do not install the weights into the app if validation mAP50 is below this (0 disables the check).",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Train even if the dataset lacks one of: hairnet, gloves, apron, face mask.",
    )
    args = parser.parse_args()
    if not args.resume and not (args.data or args.zip or args.roboflow or args.hf_face_mask):
        parser.error("give one of --data, --zip, --roboflow, --hf-face-mask (or --resume to continue a run)")
    if not 0 < args.fraction <= 1:
        parser.error("--fraction must be in (0, 1]")
    return args


def pick_device(requested):
    import torch

    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        print(f"Device: CUDA GPU ({torch.cuda.get_device_name(0)})")
        return "0"
    print("Device: CPU. No CUDA GPU is available to PyTorch on this machine, so training will be slow.")
    return "cpu"


def extract_zip(zip_path, target):
    zip_path = Path(zip_path)
    if not zip_path.is_file():
        fail(f"ZIP not found: {zip_path}")
    if target.exists() and any(target.iterdir()):
        print(f"Dataset folder already exists, reusing it: {target}")
        return target
    target.mkdir(parents=True, exist_ok=True)
    print(f"Extracting {zip_path.name} -> {target}")
    with zipfile.ZipFile(zip_path) as archive:
        root = target.resolve()
        for member in archive.infolist():
            destination = (target / member.filename).resolve()
            if root not in destination.parents and destination != root:
                fail(f"ZIP entry escapes the dataset folder: {member.filename}")
        archive.extractall(target)
    return target


def download_roboflow(spec):
    """Download a dataset version through the Roboflow export API (YOLOv8 format)."""
    import requests

    parts = [part for part in spec.strip("/").split("/") if part]
    if len(parts) != 3:
        fail("--roboflow expects workspace/project/version, e.g. sahanaworkspace/kitchen_ppe-zwcwd/1")
    workspace, project, version = parts
    api_key = (os.environ.get("ROBOFLOW_API_KEY") or "").strip()
    if not api_key:
        fail(
            "ROBOFLOW_API_KEY is not set. Create a free Roboflow account, copy the Private API Key "
            "from Settings -> API Keys, then run:  $env:ROBOFLOW_API_KEY = \"<key>\""
        )
    target = DATASETS_DIR / f"{project}-{version}"
    if target.exists() and list(target.rglob("data.yaml")):
        print(f"Dataset already downloaded: {target}")
        return target

    url = f"https://api.roboflow.com/{workspace}/{project}/{version}/yolov8"
    headers = {"Authorization": f"Bearer {api_key}"}
    link = None
    for attempt in range(120):
        response = requests.get(url, headers=headers, timeout=60)
        if response.status_code in (401, 403):
            fail(f"Roboflow rejected the API key (HTTP {response.status_code}): {response.text[:300]}")
        if response.status_code == 404:
            fail(f"Roboflow has no dataset at {workspace}/{project}/{version} (HTTP 404).")
        if response.status_code not in (200, 202):
            fail(f"Roboflow export request failed (HTTP {response.status_code}): {response.text[:300]}")
        payload = response.json()
        link = (payload.get("export") or {}).get("link")
        if link:
            break
        progress = payload.get("progress")
        print(f"Roboflow is preparing the export... {progress if progress is not None else ''}")
        time.sleep(5)
    if not link:
        fail("Roboflow did not return a download link after 10 minutes. Try again, or use --zip.")

    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = DATASETS_DIR / f"{project}-{version}.zip"
    print(f"Downloading dataset to {zip_path}")
    with requests.get(link, stream=True, timeout=120) as stream:
        if stream.status_code != 200:
            fail(f"Dataset download failed (HTTP {stream.status_code}).")
        total = int(stream.headers.get("Content-Length") or 0)
        done = 0
        next_report = 0
        with open(zip_path, "wb") as handle:
            for chunk in stream.iter_content(chunk_size=1 << 20):
                handle.write(chunk)
                done += len(chunk)
                if done >= next_report:
                    size = f"{done / 1e6:.0f} MB" + (f" of {total / 1e6:.0f} MB" if total else "")
                    print(f"  {size}")
                    next_report = done + 200 * (1 << 20)
    return extract_zip(zip_path, target)


def download_hf_face_mask(raw_dir=None, val_count=150, synth_kitchen_aug=True):
    """Download & convert hmnshudhmn24/face-mask-detection (VOC XML) into YOLO train/val splits."""
    target = DATASETS_DIR / "hf_face_mask_yolo"
    yaml_path = target / "data.yaml"
    if yaml_path.is_file() and count_images(target / "images" / "train") > 0:
        print(f"Dataset already prepared: {target}")
        return yaml_path

    import random
    import cv2
    import numpy as np

    random.seed(42)
    np.random.seed(42)

    if raw_dir is None:
        from huggingface_hub import snapshot_download

        raw_dir = DATASETS_DIR / "hf_face_mask_raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        print("Downloading public face-mask dataset from Hugging Face (hmnshudhmn24/face-mask-detection)...")
        snapshot_download(
            repo_id="hmnshudhmn24/face-mask-detection",
            repo_type="dataset",
            local_dir=str(raw_dir),
            max_workers=4,
        )
    raw_dir = Path(raw_dir)
    for split in ("train", "val"):
        (target / "images" / split).mkdir(parents=True, exist_ok=True)
        (target / "labels" / split).mkdir(parents=True, exist_ok=True)

    xmls = sorted((raw_dir / "annotations").glob("*.xml"))
    if not xmls:
        fail(f"No XML annotations found under {raw_dir / 'annotations'}")

    def numeric_key(path):
        digits = "".join(ch for ch in path.stem if ch.isdigit())
        return (int(digits) if digits else 0, path.stem)

    xmls.sort(key=numeric_key)
    synth_count = 0
    for idx, xml_path in enumerate(xmls):
        split = "val" if idx < val_count else "train"
        root = ET.fromstring(xml_path.read_text(encoding="utf-8"))
        filename = (root.findtext("filename") or f"{xml_path.stem}.png").strip()
        img_src = raw_dir / "images" / filename
        if not img_src.is_file():
            img_src = raw_dir / "images" / f"{xml_path.stem}.png"
        if not img_src.is_file():
            continue
        size = root.find("size")
        width = max(1.0, float(size.findtext("width") or 1))
        height = max(1.0, float(size.findtext("height") or 1))
        lines = []
        has_no_mask = False
        for obj in root.findall("object"):
            name = (obj.findtext("name") or "").strip().lower()
            # Improperly worn masks count as NO-Mask so chefs must cover nose & mouth.
            cls_id = 0 if name == "with_mask" else 1
            if cls_id == 1:
                has_no_mask = True
            box = obj.find("bndbox")
            x1 = max(0.0, min(width, float(box.findtext("xmin") or 0)))
            y1 = max(0.0, min(height, float(box.findtext("ymin") or 0)))
            x2 = max(0.0, min(width, float(box.findtext("xmax") or 0)))
            y2 = max(0.0, min(height, float(box.findtext("ymax") or 0)))
            if x2 <= x1 or y2 <= y1:
                continue
            cx = ((x1 + x2) / 2.0) / width
            cy = ((y1 + y2) / 2.0) / height
            bw = (x2 - x1) / width
            bh = (y2 - y1) / height
            lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        shutil.copy2(img_src, target / "images" / split / img_src.name)
        (target / "labels" / split / f"{img_src.stem}.txt").write_text("\n".join(lines), encoding="utf-8")

        # Synthesize kitchen-lighting augmented copies strictly from TRAIN NO-Mask images
        # to counter the ~3.85:1 Mask vs NO-Mask imbalance without touching the held-out val split.
        if synth_kitchen_aug and split == "train" and has_no_mask:
            img = cv2.imread(str(img_src))
            if img is not None:
                aug = img.astype(np.float32)
                if synth_count % 2 == 0:
                    gain = np.array([0.88, 0.98, 1.12], dtype=np.float32) * random.uniform(0.82, 1.15)
                else:
                    gain = np.array([1.10, 1.02, 0.90], dtype=np.float32) * random.uniform(0.80, 1.12)
                aug = np.clip(aug * gain + random.uniform(-12, 12), 0, 255).astype(np.uint8)
                if random.random() < 0.5:
                    aug = cv2.GaussianBlur(aug, (3, 3), 0.7)
                aug = cv2.flip(aug, 1)
                flipped = []
                for ln in lines:
                    c, cx_s, cy_s, bw_s, bh_s = ln.split()
                    flipped.append(f"{c} {1.0 - float(cx_s):.6f} {cy_s} {bw_s} {bh_s}")
                out_stem = f"{img_src.stem}_synth_kitchen"
                cv2.imwrite(
                    str(target / "images" / "train" / f"{out_stem}.jpg"),
                    aug,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 88],
                )
                (target / "labels" / "train" / f"{out_stem}.txt").write_text("\n".join(flipped), encoding="utf-8")
                synth_count += 1

    spec = {
        "train": str((target / "images" / "train").resolve()),
        "val": str((target / "images" / "val").resolve()),
        "names": {0: "Mask", 1: "NO-Mask"},
    }
    yaml_path.write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    return yaml_path


def find_data_yaml(folder):
    candidates = sorted(Path(folder).rglob("data.yaml"), key=lambda path: len(path.parts))
    if not candidates:
        fail(f"No data.yaml found under {folder}. Export the dataset in YOLOv8 format.")
    return candidates[0]


def class_names(data):
    names = data.get("names")
    if isinstance(names, dict):
        return {int(key): str(value) for key, value in names.items()}
    return {index: str(value) for index, value in enumerate(names or [])}


def resolve_split(root, raw):
    """Find a split's image folder whichever way the yaml spells its path."""
    if not raw:
        return None
    text = str(raw)
    options = [Path(text), root / text]
    if text.startswith("../"):
        options.append(root / text[3:])
    for option in options:
        if option.is_dir():
            return option.resolve()
    return None


def prepare_dataset(yaml_path, allow_partial):
    """Check the classes and write a data file with absolute paths next to the original."""
    yaml_path = Path(yaml_path).resolve()
    if not yaml_path.is_file():
        fail(f"data.yaml not found: {yaml_path}")
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    names = class_names(data)
    if not names:
        fail(f"{yaml_path} lists no class names.")

    root = Path(data["path"]).resolve() if data.get("path") and Path(data["path"]).is_absolute() else yaml_path.parent
    train = resolve_split(root, data.get("train"))
    val = resolve_split(root, data.get("val") or data.get("valid"))
    test = resolve_split(root, data.get("test"))
    if train is None:
        fail(f"Training images folder from {yaml_path.name} does not exist ({data.get('train')}).")
    if val is None:
        fail(f"Validation images folder from {yaml_path.name} does not exist ({data.get('val')}).")

    mapping = map_model_classes(names)
    print("Dataset classes:", ", ".join(names[index] for index in sorted(names)))
    for key, meta in PPE_ITEMS.items():
        state = f"class '{mapping[key]}'" if key in mapping else "NOT IN THIS DATASET"
        print(f"  {meta['label']:<10} -> {state}")
    ignored = [name for name in names.values() if name not in mapping.values()]
    if ignored:
        print("  Classes the app will ignore (no SOP item):", ", ".join(ignored))
    missing = [PPE_ITEMS[key]["label"] for key in PPE_ITEMS if key not in mapping]
    if missing and not allow_partial:
        fail(
            "The dataset has no class for: "
            + ", ".join(missing)
            + ". The app would show those as not configured. Use --allow-partial to train anyway."
        )

    prepared = {"train": str(train), "val": str(val), "names": names}
    if test is not None:
        prepared["test"] = str(test)
    out_path = yaml_path.with_name("data_sop.yaml")
    out_path.write_text(yaml.safe_dump(prepared, sort_keys=False, allow_unicode=True), encoding="utf-8")
    counts = {
        "train_images": count_images(train),
        "val_images": count_images(val),
    }
    print(f"Images: {counts['train_images']} train, {counts['val_images']} validation")
    if counts["train_images"] == 0 or counts["val_images"] == 0:
        fail("The dataset has an empty train or validation split.")
    return out_path, names, mapping, counts


def count_images(folder):
    return sum(1 for path in Path(folder).rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES)


def epochs_completed(run_dir):
    results = Path(run_dir) / "results.csv"
    if not results.is_file():
        return None
    with open(results, newline="", encoding="utf-8") as handle:
        return max(0, sum(1 for _ in csv.reader(handle)) - 1)


def install_weights(best, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        stamp = datetime.fromtimestamp(output.stat().st_mtime).strftime("%Y%m%d-%H%M%S")
        backup = output.with_name(f"{output.stem}.{stamp}{output.suffix}")
        output.rename(backup)
        print(f"Kept the previous weights as {backup.name}")
    shutil.copy2(best, output)
    return output


def main():
    args = parse_args()
    from ultralytics import YOLO

    base_weights = Path(args.base)
    if not base_weights.is_file():
        fail(f"Base weights missing: {base_weights}")
    device = pick_device(args.device)
    run_dir = Path(args.project) / args.name
    last = run_dir / "weights" / "last.pt"

    source_yaml = None
    if args.data:
        source_yaml = Path(args.data)
    elif args.zip:
        source_yaml = find_data_yaml(extract_zip(args.zip, DATASETS_DIR / Path(args.zip).stem))
    elif args.roboflow:
        source_yaml = find_data_yaml(download_roboflow(args.roboflow))
    elif args.hf_face_mask:
        source_yaml = download_hf_face_mask()
        args.allow_partial = True

    if args.resume:
        if not last.is_file():
            fail(f"Nothing to resume: {last} does not exist.")
        run_args = yaml.safe_load((run_dir / "args.yaml").read_text(encoding="utf-8"))
        # A dataset source given with --resume restores the data first (e.g. a new Colab
        # session where the run folder survived on Drive but the dataset did not).
        data_yaml, names, mapping, counts = prepare_dataset(source_yaml or run_args["data"], allow_partial=True)
        if data_yaml.resolve() != Path(run_args["data"]).resolve():
            fail(
                f"This run was started on {run_args['data']} but the dataset is now at {data_yaml}. "
                "Put the dataset back at the original location to resume."
            )
        # Report the settings the run was started with, not this command's defaults.
        args.epochs = run_args.get("epochs", args.epochs)
        args.imgsz = run_args.get("imgsz", args.imgsz)
        args.batch = run_args.get("batch", args.batch)
        args.fraction = run_args.get("fraction", args.fraction)
        print(f"Resuming {last}")
        started = time.time()
        YOLO(str(last)).train(resume=True)
    else:
        data_yaml, names, mapping, counts = prepare_dataset(source_yaml, args.allow_partial)
        used = int(counts["train_images"] * args.fraction)
        print(
            f"Training {base_weights.name} for up to {args.epochs} epochs on ~{used} images, "
            f"imgsz {args.imgsz}, batch {args.batch}, device {device}"
        )
        started = time.time()
        YOLO(str(base_weights)).train(
            data=str(data_yaml),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            workers=args.workers,
            device=device,
            patience=args.patience,
            fraction=args.fraction,
            project=str(Path(args.project)),
            name=args.name,
            exist_ok=True,
            plots=True,
            verbose=True,
        )
    train_minutes = (time.time() - started) / 60

    best = run_dir / "weights" / "best.pt"
    if not best.is_file():
        fail(f"Training produced no best.pt in {run_dir / 'weights'}")

    print("Validating best.pt on the validation split...")
    metrics = YOLO(str(best)).val(
        data=str(data_yaml),
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=device,
        split="val",
        project=str(Path(args.project)),
        name=f"{args.name}_val",
        exist_ok=True,
        plots=False,
        verbose=False,
    )
    box = metrics.box
    per_class = {}
    for position, class_index in enumerate(box.ap_class_index):
        per_class[names[int(class_index)]] = {
            "precision": round(float(box.p[position]), 4),
            "recall": round(float(box.r[position]), 4),
            "map50": round(float(box.ap50[position]), 4),
            "map50_95": round(float(box.ap[position]), 4),
        }
    report = {
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": str(data_yaml),
        "source": args.roboflow or args.zip or args.data or ("hmnshudhmn24/face-mask-detection" if args.hf_face_mask else "resumed run"),
        "base_weights": base_weights.name,
        "classes": [names[index] for index in sorted(names)],
        "sop_items": mapping,
        "train_images": counts["train_images"],
        "train_fraction": args.fraction,
        "val_images": counts["val_images"],
        "epochs_requested": args.epochs,
        "epochs_completed": epochs_completed(run_dir),
        "imgsz": args.imgsz,
        "device": "cpu" if device == "cpu" else f"cuda:{device}",
        "train_minutes": round(train_minutes, 1),
        "metrics": {
            "precision": round(float(box.mp), 4),
            "recall": round(float(box.mr), 4),
            "map50": round(float(box.map50), 4),
            "map50_95": round(float(box.map), 4),
        },
        "per_class": per_class,
    }
    print(json.dumps(report["metrics"], indent=2))
    for name, row in per_class.items():
        print(f"  {name:<12} P {row['precision']:.3f}  R {row['recall']:.3f}  mAP50 {row['map50']:.3f}")
    (run_dir / "sop_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    if args.min_map50 > 0 and report["metrics"]["map50"] < args.min_map50:
        print(
            f"NOT INSTALLED: validation mAP50 {report['metrics']['map50']:.3f} is below --min-map50 "
            f"{args.min_map50}. The weights stay in {best}. Train longer (more epochs / larger --fraction) "
            "or rerun with --min-map50 0 to install them anyway."
        )
        sys.exit(2)

    output = install_weights(best, args.output)
    output.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Installed {output}")
    print("Restart the web app (python app.py) so it loads the new weights.")


if __name__ == "__main__":
    main()

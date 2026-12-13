"""Install the exact demo checkpoints directly from their upstream repositories."""

import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
MODELS = (
    (
        "yolov8n.pt",
        "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt",
        "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36",
    ),
    (
        "models/kitchen_sop_ppe.pt",
        "https://huggingface.co/KhawlaQuraan/hairnet-gloves-yolov8-finetuned-v3/resolve/ba26a98a3410d5e823e53e61eece73af03ea4202/best.pt",
        "53654a031019c050dac98e88891f92a0e404fae67029f7dd41c2cc100e338dea",
    ),
    (
        "models/hf_apron_best.pt",
        "https://huggingface.co/Yasir-Bhatti/apron-detector/resolve/d18b3d073e58ad49d63c3236046d6010e84cd4ff/apron_detector_best.pt",
        "2f51fd78edee6259370147b9ad505b381c6d9efca400f648eb5770306b0742ec",
    ),
    (
        "models/hf_safetyvision_v2_best.pt",
        "https://huggingface.co/ayushgupta7777/safetyvision-yolov8/resolve/56a71758b55f0e9f2b4b2d6b51a779a1f882da10/v2/best.pt",
        "7863be4700dcf831579d610bb3fe3668fb29fb22ab17ca027b55e94b88bfff7a",
    ),
)


def install(relative_path, url, expected_digest):
    dest = ROOT / relative_path
    if dest.exists():
        with dest.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != expected_digest:
                raise ValueError(f"{relative_path} differs from the demo checkpoint; left unchanged.")
        print(f"Verified existing {relative_path}", flush=True)
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {relative_path}", flush=True)
    temp = None
    try:
        digest = hashlib.sha256()
        with urlopen(url, timeout=60) as source, NamedTemporaryFile(dir=dest.parent, delete=False) as target:
            temp = Path(target.name)
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
                target.write(block)
        if digest.hexdigest() != expected_digest:
            raise ValueError(f"Checksum mismatch: {relative_path}; downloaded file not installed.")
        os.replace(temp, dest)
        print(f"Verified and installed {relative_path}", flush=True)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


if __name__ == "__main__":
    for spec in MODELS:
        if spec[0] == "models/hf_safetyvision_v2_best.pt" and (ROOT / "models" / "kitchen_sop_mask.pt").exists():
            print("Skipping fallback models/hf_safetyvision_v2_best.pt (trained models/kitchen_sop_mask.pt already installed)", flush=True)
            continue
        install(*spec)

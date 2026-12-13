"""Build a clean submission ZIP without private runtime data or large third-party weights."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent
FILES = (
    ".env.example",
    ".gitignore",
    "README.md",
    "SYSTEM_ARCHITECTURE.md",
    "DATABASE_SCHEMA.md",
    "app.py",
    "ppe_registry.py",
    "requirements.txt",
    "setup_models.py",
    "verify_demo.py",
    "make_submission.py",
    "train_ppe_model.py",
    "colab_train_ppe_model.ipynb",
    "models/kitchen_sop_ppe.json",
    "models/kitchen_sop_mask.json",
    "models/kitchen_sop_mask.pt",
    "static/css/app.css",
    "static/favicon.svg",
    "static/js/app.js",
    "tests/conftest.py",
    "tests/test_compliance.py",
)


def main():
    output = ROOT / "dist" / "Kitchen-SOP-Submission.zip"
    templates = sorted(path.relative_to(ROOT).as_posix() for path in (ROOT / "templates").glob("*.html"))
    if "templates/base.html" not in templates:
        raise FileNotFoundError("Cannot build the submission without the app templates.")
    output.parent.mkdir(exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        with ZipFile(temp, "w", ZIP_DEFLATED) as archive:
            for name in (*FILES, *templates):
                archive.write(ROOT / name, f"Kitchen-SOP/{name}")
        with ZipFile(temp) as archive:
            if archive.testzip() is not None:
                raise OSError("The submission archive did not pass its integrity check.")
        os.replace(temp, output)
    finally:
        temp.unlink(missing_ok=True)
    print(output)


if __name__ == "__main__":
    main()

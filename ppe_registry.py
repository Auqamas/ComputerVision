"""Kitchen SOP PPE items shared by the web app and the training script.

An item is only ever enforced when the loaded PPE weights contain a class that
maps to it here. Nothing in this module claims a detection on its own.
"""

import re

# Order here is the order used in overlays, the SOP page and reports.
PPE_ITEMS = {
    "net_cap": {
        "label": "Net Cap",
        "icon": "net_cap",
        "rule": "require_net_cap",
        "violation": "missing_net_cap",
        "issue": "missing Net Cap (Hairnet)",
        "type_label": "Missing Net Cap",
        "aliases": ("hairnet", "hair net", "hairnets", "net cap", "netcap", "hair cap", "haircap"),
        # Absence classes some weights expose (e.g. "Bare Hair"): evidence the item is NOT worn.
        "absence_aliases": ("hair", "head", "hairnet", "hair net", "net cap"),
        "color": (78, 143, 109),
        "max_per_person": 1,
    },
    "gloves": {
        "label": "Gloves",
        "icon": "gloves",
        "rule": "require_gloves",
        "violation": "missing_gloves",
        "issue": "missing gloves",
        "type_label": "Missing gloves",
        "aliases": ("glove", "gloves", "hand glove", "hand gloves"),
        "absence_aliases": ("hand", "hands", "glove", "gloves"),
        "color": (140, 98, 47),
        "max_per_person": 2,
    },
    "apron": {
        "label": "Apron",
        "icon": "apron",
        "rule": "require_apron",
        "violation": "missing_apron",
        "issue": "missing apron",
        "type_label": "Missing apron",
        "aliases": ("apron", "aprons"),
        "absence_aliases": ("apron", "aprons"),
        "color": (150, 96, 150),
        "max_per_person": 1,
    },
    "face_mask": {
        "label": "Face Mask",
        "icon": "face_mask",
        "rule": "require_face_mask",
        "violation": "missing_face_mask",
        "issue": "missing face mask",
        "type_label": "Missing face mask",
        "aliases": ("mask", "masks", "face mask", "facemask", "face masks"),
        "absence_aliases": ("mask", "masks", "face mask", "facemask"),
        "color": (168, 118, 52),
        "max_per_person": 1,
    },
}

# Kitchen objects worth counting from the COCO person model (class name -> icon id).
# These are informational only; they never change a chef's compliance status.
KITCHEN_OBJECTS = {
    "knife": "knife",
    "bowl": "bowl",
    "bottle": "bottle",
    "cup": "cup",
    "fork": "fork",
    "spoon": "spoon",
    "cell phone": "phone",
    "oven": "oven",
    "microwave": "microwave",
    "sink": "sink",
    "refrigerator": "refrigerator",
    "dining table": "table",
}

# Classes such as "no_mask" or "incorrect_mask" describe the absence of PPE.
# They must never be counted as the PPE item being worn.
NEGATIVE_WORDS = {
    "no",
    "not",
    "non",
    "without",
    "missing",
    "incorrect",
    "improper",
    "wrong",
    "bad",
    "bare",  # e.g. "Bare Hand" / "Bare Hair" from hairnet-gloves weights
}
POSITIVE_PREFIXES = ("with ", "wearing ", "has ")

VIOLATION_LABELS = {meta["violation"]: meta["type_label"] for meta in PPE_ITEMS.values()}


def normalize_class_name(name):
    text = re.sub(r"[-_/]+", " ", str(name or "").strip().lower())
    return re.sub(r"\s+", " ", text)


def ppe_item_for_class(name):
    """Return the PPE item key a model class name stands for, or None."""
    text = normalize_class_name(name)
    if not text:
        return None
    if NEGATIVE_WORDS.intersection(text.split()):
        return None
    for prefix in POSITIVE_PREFIXES:
        if text.startswith(prefix):
            text = text[len(prefix):]
            break
    for key, meta in PPE_ITEMS.items():
        if text in meta["aliases"]:
            return key
    return None


def absence_item_for_class(name):
    """Return the PPE item an *absence* class refers to, or None.

    "Bare Hand" -> gloves, "Bare Hair" -> net_cap, "NO-Mask" -> face_mask, ...
    Such boxes are evidence the item is missing, never that it is worn.
    """
    text = normalize_class_name(name)
    if not text:
        return None
    words = text.split()
    if not NEGATIVE_WORDS.intersection(words):
        return None
    remainder = " ".join(word for word in words if word not in NEGATIVE_WORDS)
    for key, meta in PPE_ITEMS.items():
        if remainder in meta.get("absence_aliases", ()):
            return key
    return None


def _ordered_names(names):
    if isinstance(names, dict):
        return [names[index] for index in sorted(names)]
    return list(names or [])


def map_model_classes(names):
    """Map {class_id: class_name} from a model to {item_key: class_name}.

    If two classes map to the same item the first (lowest id) wins.
    """
    mapping = {}
    for class_name in _ordered_names(names):
        key = ppe_item_for_class(class_name)
        if key and key not in mapping:
            mapping[key] = str(class_name)
    return mapping


def map_absence_classes(names):
    """{item_key: class_name} for absence classes the model exposes."""
    mapping = {}
    for class_name in _ordered_names(names):
        key = absence_item_for_class(class_name)
        if key and key not in mapping:
            mapping[key] = str(class_name)
    return mapping

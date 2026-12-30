"""Bridge to the historical native loaders in an authorized official checkout.

Set GRAPHCOUPLE_OFFICIAL_REPO to the root containing scripts/official_full.
The original loader controls its environment, device policy and weight locations.
"""
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

OFFICIAL_COMMIT = "15ca664368601c994e2e451c50c5a810084288ac"


def _as_row(value):
    if hasattr(value, "detach"):
        value = value.detach().float().cpu().numpy()
    row = np.asarray(value, dtype=np.float32)
    if row.ndim != 2 or row.shape[0] != 1:
        raise ValueError("Historical encoder must return one row per item")
    return row[0]


class OfficialEncoder:
    def __init__(self, model, weights_root):
        self.model = model
        self.weights_root = weights_root

    def encode_images(self, rows):
        from PIL import Image

        result = []
        for row in rows:
            image_path = Path(row["path"])
            if not image_path.is_absolute():
                image_path = self.weights_root / image_path
            with Image.open(image_path) as image:
                result.append(_as_row(self.model.encode_images([image.convert("RGB")])))
        return np.stack(result)

    def encode_queries(self, rows):
        encode = getattr(self.model, "encode_texts", None) or self.model.encode
        return np.stack([_as_row(encode([row["query"]])) for row in rows])


def load(spec, weights_root):
    root = Path(os.environ["GRAPHCOUPLE_OFFICIAL_REPO"]).resolve()
    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if revision != OFFICIAL_COMMIT:
        raise ValueError(f"Historical loader checkout must be {OFFICIAL_COMMIT}")
    sys.path.insert(0, str(root / "scripts/official_full"))
    from loaders import load_model

    model, metadata = load_model(spec["id"])
    if metadata["parameters"] != spec["loaded_parameters"]:
        raise ValueError(f"Loaded parameter count differs for {spec['id']}")
    if sorted(metadata["parameter_dtypes"]) != sorted(spec["parameter_dtypes"]):
        raise ValueError(f"Loaded dtype list differs for {spec['id']}")
    return OfficialEncoder(model, weights_root)

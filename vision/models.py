"""MediaPipe Tasks model bundles.

The Tasks API loads its models from ``.task`` bundle files instead of shipping
them inside the wheel, so they are fetched once and cached on disk. Nothing but
the model download touches the network; frames never leave the machine.
"""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
import urllib.request
from typing import Dict, Optional

logger = logging.getLogger(__name__)

_BASE = "https://storage.googleapis.com/mediapipe-models"

MODEL_SOURCES: Dict[str, str] = {
    "hand_landmarker": f"{_BASE}/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
    "pose_landmarker_lite": f"{_BASE}/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "pose_landmarker_full": f"{_BASE}/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    "pose_landmarker_heavy": f"{_BASE}/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task",
}

# <project>/models
DEFAULT_MODEL_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models"
)

POSE_MODEL_BY_COMPLEXITY = {
    0: "pose_landmarker_lite",
    1: "pose_landmarker_full",
    2: "pose_landmarker_heavy",
}


class ModelError(RuntimeError):
    """Raised when a model bundle is missing and cannot be fetched."""


def model_path(name: str, model_dir: Optional[str] = None) -> str:
    return os.path.join(model_dir or DEFAULT_MODEL_DIR, f"{name}.task")


def ensure_model(
    name: str,
    model_dir: Optional[str] = None,
    explicit_path: Optional[str] = None,
    allow_download: bool = True,
    timeout: float = 60.0,
) -> str:
    """Return a local path to the model bundle, downloading it once if needed."""
    if explicit_path:
        if not os.path.exists(explicit_path):
            raise ModelError(f"Model file not found: {explicit_path}")
        return explicit_path

    if name not in MODEL_SOURCES:
        raise ModelError(f"Unknown model {name!r}; known: {sorted(MODEL_SOURCES)}")

    target = model_path(name, model_dir)
    if os.path.exists(target) and os.path.getsize(target) > 0:
        return target

    url = MODEL_SOURCES[name]
    if not allow_download:
        raise ModelError(
            f"Model {name!r} is missing at {target}. Download it manually:\n  {url}"
        )

    os.makedirs(os.path.dirname(target), exist_ok=True)
    logger.info("Downloading %s model (one time) from %s", name, url)
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            with tempfile.NamedTemporaryFile(
                delete=False, dir=os.path.dirname(target), suffix=".part"
            ) as tmp:
                shutil.copyfileobj(response, tmp)
                temp_name = tmp.name
        os.replace(temp_name, target)
    except Exception as exc:  # network, DNS, proxy, ...
        raise ModelError(
            f"Could not download the {name!r} model.\n"
            f"  URL:  {url}\n"
            f"  Save it as: {target}\n"
            f"  Reason: {exc}"
        ) from exc
    logger.info("Saved %s (%.1f MB)", target, os.path.getsize(target) / 1e6)
    return target

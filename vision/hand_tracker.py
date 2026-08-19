"""MediaPipe Hands wrapper (Tasks API).

Turns raw MediaPipe output into a small, stable data structure
(:class:`HandObservation`) so the gesture layer never touches MediaPipe types.

Uses ``mediapipe.tasks`` (``HandLandmarker``), which is the current API and the
only one present in MediaPipe 0.10.20+ - the legacy ``mp.solutions.hands``
module was removed there.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

import numpy as np

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from vision.models import ensure_model

# Landmark indices (MediaPipe Hands, 21 points).
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

FINGERS = ("thumb", "index", "middle", "ring", "pinky")

TIPS = {"thumb": THUMB_TIP, "index": INDEX_TIP, "middle": MIDDLE_TIP,
        "ring": RING_TIP, "pinky": PINKY_TIP}
PIPS = {"thumb": THUMB_IP, "index": INDEX_PIP, "middle": MIDDLE_PIP,
        "ring": RING_PIP, "pinky": PINKY_PIP}
MCPS = {"thumb": THUMB_MCP, "index": INDEX_MCP, "middle": MIDDLE_MCP,
        "ring": RING_MCP, "pinky": PINKY_MCP}


def _load_connections() -> Tuple[Tuple[int, int], ...]:
    """Skeleton edges for drawing, as plain index pairs."""
    try:
        raw = mp_vision.HandLandmarksConnections.HAND_CONNECTIONS
        return tuple((int(c.start), int(c.end)) for c in raw)
    except Exception:  # pragma: no cover - version fallback
        return (
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (5, 9), (9, 10), (10, 11), (11, 12),
            (9, 13), (13, 14), (14, 15), (15, 16),
            (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
        )


HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = _load_connections()


@dataclass
class HandObservation:
    """One detected hand in one frame."""

    landmarks: np.ndarray           # (21, 3) normalised image coords, z relative
    handedness: str                 # "left" / "right", from the USER's point of view
    score: float                    # handedness classification score
    world_landmarks: Optional[np.ndarray] = None   # (21, 3) metric, wrist-origin
    raw: Any = None                 # original landmark list, kept for debugging
    index: int = 0

    def point(self, idx: int) -> np.ndarray:
        return self.landmarks[idx]


@dataclass
class HandTrackerConfig:
    max_num_hands: int = 2
    model_complexity: int = 0          # accepted for compatibility; unused by Tasks
    min_detection_confidence: float = 0.6
    min_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    model_path: Optional[str] = None   # explicit .task bundle
    model_dir: Optional[str] = None
    allow_download: bool = True


class HandTracker:
    """Stateful MediaPipe HandLandmarker runner (VIDEO running mode)."""

    def __init__(
        self,
        config: Optional[HandTrackerConfig] = None,
        swap_handedness: bool = False,
    ) -> None:
        self.config = config or HandTrackerConfig()
        # MediaPipe reports handedness assuming a mirrored (selfie) input, so a
        # swap is only needed when the frame is NOT mirrored.
        self.swap_handedness = swap_handedness
        self._landmarker: Optional[Any] = None
        self._last_timestamp_ms: int = -1

    def open(self) -> "HandTracker":
        cfg = self.config
        path = ensure_model(
            "hand_landmarker",
            model_dir=cfg.model_dir,
            explicit_path=cfg.model_path,
            allow_download=cfg.allow_download,
        )
        options = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=path),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=cfg.max_num_hands,
            min_hand_detection_confidence=cfg.min_detection_confidence,
            min_hand_presence_confidence=cfg.min_presence_confidence,
            min_tracking_confidence=cfg.min_tracking_confidence,
        )
        self._landmarker = mp_vision.HandLandmarker.create_from_options(options)
        return self

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> "HandTracker":
        return self.open()

    def __exit__(self, *_exc) -> None:
        self.close()

    def _next_timestamp_ms(self, now: Optional[float]) -> int:
        """VIDEO mode requires strictly increasing timestamps."""
        stamp = int((now if now is not None else time.perf_counter()) * 1000.0)
        if stamp <= self._last_timestamp_ms:
            stamp = self._last_timestamp_ms + 1
        self._last_timestamp_ms = stamp
        return stamp

    def process(
        self, rgb_frame: np.ndarray, now: Optional[float] = None
    ) -> List[HandObservation]:
        """Run inference on an RGB frame and return the detected hands."""
        if self._landmarker is None:
            self.open()
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = self._landmarker.detect_for_video(  # type: ignore[union-attr]
            image, self._next_timestamp_ms(now)
        )

        observations: List[HandObservation] = []
        if not result.hand_landmarks:
            return observations

        for i, landmark_list in enumerate(result.hand_landmarks):
            points = np.array(
                [[lm.x, lm.y, lm.z] for lm in landmark_list], dtype=np.float32
            )
            label, score = "right", 0.0
            if i < len(result.handedness) and result.handedness[i]:
                category = result.handedness[i][0]
                label = str(category.category_name).strip().lower()
                score = float(category.score)
            if self.swap_handedness:
                label = "left" if label == "right" else "right"

            world = None
            if result.hand_world_landmarks and i < len(result.hand_world_landmarks):
                world = np.array(
                    [[lm.x, lm.y, lm.z] for lm in result.hand_world_landmarks[i]],
                    dtype=np.float32,
                )

            observations.append(
                HandObservation(
                    landmarks=points,
                    handedness=label,
                    score=score,
                    world_landmarks=world,
                    raw=landmark_list,
                    index=i,
                )
            )
        return observations

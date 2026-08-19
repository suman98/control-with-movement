"""MediaPipe Pose wrapper (Tasks API, single person, VIDEO running mode)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from vision.models import POSE_MODEL_BY_COMPLEXITY, ensure_model

# Landmark indices we actually use (MediaPipe Pose, 33 points).
NOSE = 0
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
LEFT_ELBOW, RIGHT_ELBOW = 13, 14
LEFT_WRIST, RIGHT_WRIST = 15, 16
LEFT_HIP, RIGHT_HIP = 23, 24
LEFT_KNEE, RIGHT_KNEE = 25, 26
LEFT_ANKLE, RIGHT_ANKLE = 27, 28


def _load_connections() -> Tuple[Tuple[int, int], ...]:
    try:
        raw = mp_vision.PoseLandmarksConnections.POSE_LANDMARKS
        return tuple((int(c.start), int(c.end)) for c in raw)
    except Exception:  # pragma: no cover - version fallback
        return (
            (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
            (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (24, 26), (26, 28),
        )


POSE_CONNECTIONS: Tuple[Tuple[int, int], ...] = _load_connections()


@dataclass
class PoseObservation:
    """Body landmarks for one frame."""

    landmarks: np.ndarray            # (33, 4) -> x, y, z, visibility (normalised)
    world_landmarks: Optional[np.ndarray] = None
    raw: Any = None

    def point(self, idx: int) -> np.ndarray:
        return self.landmarks[idx, :3]

    def visibility(self, idx: int) -> float:
        return float(self.landmarks[idx, 3])


@dataclass
class PoseTrackerConfig:
    model_complexity: int = 1          # 0 lite, 1 full, 2 heavy -> model bundle
    smooth_landmarks: bool = True      # accepted for compatibility; Tasks smooths
    min_detection_confidence: float = 0.6
    min_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    enable_segmentation: bool = False
    model_path: Optional[str] = None
    model_dir: Optional[str] = None
    allow_download: bool = True


class PoseTracker:
    """Stateful MediaPipe PoseLandmarker runner."""

    def __init__(self, config: Optional[PoseTrackerConfig] = None) -> None:
        self.config = config or PoseTrackerConfig()
        self._landmarker: Optional[Any] = None
        self._last_timestamp_ms: int = -1

    def open(self) -> "PoseTracker":
        cfg = self.config
        name = POSE_MODEL_BY_COMPLEXITY.get(int(cfg.model_complexity), "pose_landmarker_full")
        path = ensure_model(
            name,
            model_dir=cfg.model_dir,
            explicit_path=cfg.model_path,
            allow_download=cfg.allow_download,
        )
        options = mp_vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=path),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=cfg.min_detection_confidence,
            min_pose_presence_confidence=cfg.min_presence_confidence,
            min_tracking_confidence=cfg.min_tracking_confidence,
            output_segmentation_masks=cfg.enable_segmentation,
        )
        self._landmarker = mp_vision.PoseLandmarker.create_from_options(options)
        return self

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> "PoseTracker":
        return self.open()

    def __exit__(self, *_exc) -> None:
        self.close()

    def _next_timestamp_ms(self, now: Optional[float]) -> int:
        stamp = int((now if now is not None else time.perf_counter()) * 1000.0)
        if stamp <= self._last_timestamp_ms:
            stamp = self._last_timestamp_ms + 1
        self._last_timestamp_ms = stamp
        return stamp

    def process(
        self, rgb_frame: np.ndarray, now: Optional[float] = None
    ) -> Optional[PoseObservation]:
        if self._landmarker is None:
            self.open()
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = self._landmarker.detect_for_video(  # type: ignore[union-attr]
            image, self._next_timestamp_ms(now)
        )
        if not result.pose_landmarks:
            return None

        landmark_list = result.pose_landmarks[0]
        points = np.array(
            [[lm.x, lm.y, lm.z, getattr(lm, "visibility", 1.0) or 0.0]
             for lm in landmark_list],
            dtype=np.float32,
        )
        world = None
        if result.pose_world_landmarks:
            world = np.array(
                [[lm.x, lm.y, lm.z, getattr(lm, "visibility", 1.0) or 0.0]
                 for lm in result.pose_world_landmarks[0]],
                dtype=np.float32,
            )
        return PoseObservation(landmarks=points, world_landmarks=world, raw=landmark_list)

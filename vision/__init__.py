"""Capture and landmark extraction layer.

This package knows about cameras and MediaPipe. It knows nothing about
gestures, keys or the mouse.
"""

from .camera import Camera, CameraConfig, CameraError, FPSCounter
from .hand_tracker import (
    FINGERS,
    HAND_CONNECTIONS,
    HandObservation,
    HandTracker,
    HandTrackerConfig,
)
from .models import MODEL_SOURCES, ModelError, ensure_model
from .pose_tracker import (
    POSE_CONNECTIONS,
    PoseObservation,
    PoseTracker,
    PoseTrackerConfig,
)

__all__ = [
    "Camera",
    "CameraConfig",
    "CameraError",
    "FPSCounter",
    "FINGERS",
    "HAND_CONNECTIONS",
    "POSE_CONNECTIONS",
    "MODEL_SOURCES",
    "ModelError",
    "ensure_model",
    "HandObservation",
    "HandTracker",
    "HandTrackerConfig",
    "PoseObservation",
    "PoseTracker",
    "PoseTrackerConfig",
]

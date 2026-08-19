"""Gesture recognition layer.

Consumes landmarks from :mod:`vision`, produces semantic gesture events.
Knows nothing about keyboards, mice or the camera.
"""

from .gesture_engine import (
    EngineConfig,
    Gesture,
    GestureEngine,
    GestureEvent,
    GesturePhase,
    GestureSource,
)
from .hand_gestures import (
    FingerPatternDetector,
    GestureDetector,
    HandFeatureConfig,
    HandFeatures,
    HandGestureRecognizer,
    HandGestureResult,
    build_custom_detectors,
    build_default_detectors,
    extract_features,
)
from .pose_gestures import (
    DirectionalJumpDetector,
    StepDetector,
    PoseFeatureConfig,
    PoseFeatures,
    PoseGestureDetector,
    PoseGestureRecognizer,
    PoseGestureResult,
    build_default_pose_detectors,
)

__all__ = [
    "EngineConfig",
    "Gesture",
    "GestureEngine",
    "GestureEvent",
    "GesturePhase",
    "GestureSource",
    "FingerPatternDetector",
    "GestureDetector",
    "HandFeatureConfig",
    "HandFeatures",
    "HandGestureRecognizer",
    "HandGestureResult",
    "build_custom_detectors",
    "build_default_detectors",
    "extract_features",
    "DirectionalJumpDetector",
    "StepDetector",
    "PoseFeatureConfig",
    "PoseFeatures",
    "PoseGestureDetector",
    "PoseGestureRecognizer",
    "PoseGestureResult",
    "build_default_pose_detectors",
]

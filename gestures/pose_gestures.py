"""Body (pose) gesture recognition.

Completely independent from the hand pipeline: different landmarks, different
detectors, different feature type. Body gestures need history (jumping, arm
movement) and a slowly adapting "standing height" baseline, both of which live
in :class:`PoseGestureRecognizer`.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from vision.pose_tracker import (
    LEFT_ANKLE,
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    LEFT_WRIST,
    RIGHT_ANKLE,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    PoseObservation,
)


def _clamp01(value: float) -> float:
    return 0.0 if value < 0.0 else (1.0 if value > 1.0 else value)


def _ramp(value: float, low: float, high: float) -> float:
    if high <= low:
        return 1.0 if value >= high else 0.0
    return _clamp01((value - low) / (high - low))


@dataclass
class PoseFeatureConfig:
    raise_margin: float = 0.10
    lean_angle: float = 12.0
    crouch_drop: float = 0.13
    jump_rise: float = 0.07
    jump_speed: float = 0.35
    arm_speed: float = 0.9
    baseline_alpha: float = 0.02
    min_visibility: float = 0.5


@dataclass
class PoseFeatures:
    """Semantic description of the body, in *user* left/right terms."""

    observation: PoseObservation
    config: PoseFeatureConfig
    torso: float                    # shoulder-mid to hip-mid distance (scale unit)
    shoulder_mid: np.ndarray
    hip_mid: np.ndarray
    lean_deg: float                 # signed torso tilt, + = user's right
    left_raise: float               # how far the user's left wrist clears the shoulder
    right_raise: float
    height_delta: float             # +down / -up, relative to the standing baseline
    vertical_speed: float           # torso lengths per second, + = moving up
    arm_speed: float                # fastest wrist speed, torso lengths per second
    knee_bend: float                # 0..1, 1 = deeply bent
    visible: bool = True
    baseline: float = 0.0


class PoseGestureDetector:
    """Base class for body gesture detectors."""

    name: str = "unnamed"

    def detect(self, features: PoseFeatures) -> float:  # pragma: no cover - abstract
        raise NotImplementedError


class HandRaisedDetector(PoseGestureDetector):
    def __init__(self, side: str) -> None:
        self.side = side
        self.name = f"{side}_hand_raised"

    def detect(self, features: PoseFeatures) -> float:
        margin = features.config.raise_margin
        value = features.left_raise if self.side == "left" else features.right_raise
        return _ramp(value, margin, margin * 3.0)


class BothHandsRaisedDetector(PoseGestureDetector):
    name = "both_hands_raised"

    def detect(self, features: PoseFeatures) -> float:
        margin = features.config.raise_margin
        left = _ramp(features.left_raise, margin, margin * 3.0)
        right = _ramp(features.right_raise, margin, margin * 3.0)
        return float(min(left, right))


class LeanDetector(PoseGestureDetector):
    def __init__(self, side: str) -> None:
        self.side = side
        self.name = f"lean_{side}"
        self._sign = 1.0 if side == "right" else -1.0

    def detect(self, features: PoseFeatures) -> float:
        angle = features.lean_deg * self._sign
        threshold = features.config.lean_angle
        return _ramp(angle, threshold, threshold * 2.2)


class CrouchDetector(PoseGestureDetector):
    name = "crouch"

    def detect(self, features: PoseFeatures) -> float:
        drop = _ramp(features.height_delta, features.config.crouch_drop,
                     features.config.crouch_drop * 2.4)
        # Bent knees make the crouch unambiguous when the whole body is visible.
        return float(min(1.0, drop * 0.75 + features.knee_bend * 0.35))


class JumpDetector(PoseGestureDetector):
    name = "jump"

    def detect(self, features: PoseFeatures) -> float:
        rise = _ramp(-features.height_delta, features.config.jump_rise,
                     features.config.jump_rise * 2.5)
        speed = _ramp(features.vertical_speed, features.config.jump_speed,
                      features.config.jump_speed * 2.5)
        if rise <= 0.0 or speed <= 0.0:
            return 0.0
        return float(0.5 * rise + 0.5 * speed)


class StandingDetector(PoseGestureDetector):
    name = "standing"

    def detect(self, features: PoseFeatures) -> float:
        cfg = features.config
        settled = 1.0 - _ramp(abs(features.height_delta), cfg.crouch_drop * 0.5,
                              cfg.crouch_drop)
        upright = 1.0 - _ramp(abs(features.lean_deg), cfg.lean_angle * 0.6, cfg.lean_angle)
        calm = 1.0 - _ramp(features.arm_speed, cfg.arm_speed * 0.5, cfg.arm_speed)
        return float(min(settled, upright, calm))


class ArmMovementDetector(PoseGestureDetector):
    name = "arm_movement"

    def detect(self, features: PoseFeatures) -> float:
        return _ramp(features.arm_speed, features.config.arm_speed,
                     features.config.arm_speed * 2.5)


def build_default_pose_detectors() -> List[PoseGestureDetector]:
    return [
        HandRaisedDetector("left"),
        HandRaisedDetector("right"),
        BothHandsRaisedDetector(),
        LeanDetector("left"),
        LeanDetector("right"),
        CrouchDetector(),
        JumpDetector(),
        StandingDetector(),
        ArmMovementDetector(),
    ]


@dataclass
class PoseGestureResult:
    gestures: List[Tuple[str, float]] = field(default_factory=list)
    features: Optional[PoseFeatures] = None
    scores: Dict[str, float] = field(default_factory=dict)


class PoseGestureRecognizer:
    """Stateful pose recognizer (keeps a short history and a height baseline)."""

    def __init__(
        self,
        detectors: Optional[Sequence[PoseGestureDetector]] = None,
        feature_config: Optional[PoseFeatureConfig] = None,
        min_confidence: float = 0.6,
        swap_sides: bool = True,
        history: int = 8,
    ) -> None:
        self.detectors: List[PoseGestureDetector] = list(
            detectors if detectors is not None else build_default_pose_detectors()
        )
        self.feature_config = feature_config or PoseFeatureConfig()
        self.min_confidence = min_confidence
        # A mirrored frame swaps MediaPipe's anatomical labels; swap them back
        # so "left" always means the user's own left side.
        self.swap_sides = swap_sides
        self._history: Deque[Tuple[float, float, float, float]] = deque(maxlen=max(3, history))
        self._baseline: Optional[float] = None

    def add_detector(self, detector: PoseGestureDetector) -> None:
        self.detectors.append(detector)

    def reset(self) -> None:
        """Forget the baseline and history (used when tracking is lost)."""
        self._history.clear()
        self._baseline = None

    # -- features ----------------------------------------------------------
    def extract_features(
        self, observation: PoseObservation, now: Optional[float] = None
    ) -> PoseFeatures:
        now = time.perf_counter() if now is None else now
        cfg = self.feature_config
        lms = observation.landmarks

        l_shoulder_i, r_shoulder_i = LEFT_SHOULDER, RIGHT_SHOULDER
        l_wrist_i, r_wrist_i = LEFT_WRIST, RIGHT_WRIST
        l_hip_i, r_hip_i = LEFT_HIP, RIGHT_HIP
        l_knee_i, r_knee_i = LEFT_KNEE, RIGHT_KNEE
        l_ankle_i, r_ankle_i = LEFT_ANKLE, RIGHT_ANKLE
        if self.swap_sides:
            l_shoulder_i, r_shoulder_i = r_shoulder_i, l_shoulder_i
            l_wrist_i, r_wrist_i = r_wrist_i, l_wrist_i
            l_hip_i, r_hip_i = r_hip_i, l_hip_i
            l_knee_i, r_knee_i = r_knee_i, l_knee_i
            l_ankle_i, r_ankle_i = r_ankle_i, l_ankle_i

        shoulder_mid = (lms[l_shoulder_i, :2] + lms[r_shoulder_i, :2]) / 2.0
        hip_mid = (lms[l_hip_i, :2] + lms[r_hip_i, :2]) / 2.0
        torso = float(np.linalg.norm(shoulder_mid - hip_mid))
        torso = max(torso, 1e-3)

        visible = min(
            float(lms[l_shoulder_i, 3]),
            float(lms[r_shoulder_i, 3]),
            float(lms[l_hip_i, 3]),
            float(lms[r_hip_i, 3]),
        ) >= cfg.min_visibility

        # Torso tilt: 0 deg is upright, positive means leaning to the user's right.
        dx = float(shoulder_mid[0] - hip_mid[0])
        dy = float(hip_mid[1] - shoulder_mid[1])
        lean_deg = math.degrees(math.atan2(dx, max(dy, 1e-6)))
        if not self.swap_sides:
            # Un-mirrored frame: image-right is the user's left.
            lean_deg = -lean_deg

        # Wrist above shoulder, normalised by torso length (y grows downwards).
        left_raise = float(lms[l_shoulder_i, 1] - lms[l_wrist_i, 1]) / torso
        right_raise = float(lms[r_shoulder_i, 1] - lms[r_wrist_i, 1]) / torso
        if float(lms[l_wrist_i, 3]) < cfg.min_visibility:
            left_raise = -1.0
        if float(lms[r_wrist_i, 3]) < cfg.min_visibility:
            right_raise = -1.0

        # Height baseline: normalised shoulder height, adapted slowly so slow
        # drift (chair, distance) does not register as a crouch.
        height = float(shoulder_mid[1]) / torso
        if self._baseline is None:
            self._baseline = height
        height_delta = height - self._baseline

        vertical_speed = 0.0
        arm_speed = 0.0
        if self._history:
            t0, h0, lw0, rw0 = self._history[0]
            dt = now - t0
            if dt > 1e-3:
                vertical_speed = (h0 - height) / dt          # + = moving up
                arm_speed = max(
                    abs(float(lms[l_wrist_i, 1]) / torso - lw0),
                    abs(float(lms[r_wrist_i, 1]) / torso - rw0),
                ) / dt
        self._history.append(
            (now, height, float(lms[l_wrist_i, 1]) / torso, float(lms[r_wrist_i, 1]) / torso)
        )

        # Only adapt the baseline while roughly still, so a held crouch stays a crouch.
        if abs(vertical_speed) < cfg.jump_speed * 0.5:
            self._baseline += cfg.baseline_alpha * height_delta

        knee_bend = 0.0
        if min(float(lms[l_knee_i, 3]), float(lms[l_ankle_i, 3])) >= cfg.min_visibility:
            thigh = abs(float(lms[l_knee_i, 1] - lms[l_hip_i, 1])) / torso
            shin = abs(float(lms[l_ankle_i, 1] - lms[l_knee_i, 1])) / torso
            knee_bend = 1.0 - _ramp(thigh + shin, 1.2, 2.0)

        return PoseFeatures(
            observation=observation,
            config=cfg,
            torso=torso,
            shoulder_mid=shoulder_mid.astype(np.float32),
            hip_mid=hip_mid.astype(np.float32),
            lean_deg=lean_deg,
            left_raise=left_raise,
            right_raise=right_raise,
            height_delta=height_delta,
            vertical_speed=vertical_speed,
            arm_speed=arm_speed,
            knee_bend=knee_bend,
            visible=visible,
            baseline=float(self._baseline),
        )

    # -- recognition -------------------------------------------------------
    def recognize(
        self, observation: Optional[PoseObservation], now: Optional[float] = None
    ) -> PoseGestureResult:
        if observation is None:
            self.reset()
            return PoseGestureResult()

        features = self.extract_features(observation, now=now)
        if not features.visible:
            return PoseGestureResult(features=features)

        scores: Dict[str, float] = {}
        for detector in self.detectors:
            confidence = float(detector.detect(features))
            if confidence > 0.0:
                scores[detector.name] = confidence

        active = {n: c for n, c in scores.items() if c >= self.min_confidence}

        # Mutually exclusive families: keep the most specific gesture only.
        if "both_hands_raised" in active:
            active.pop("left_hand_raised", None)
            active.pop("right_hand_raised", None)
        if "jump" in active or "crouch" in active:
            active.pop("standing", None)
        if "jump" in active:
            active.pop("crouch", None)

        gestures = sorted(active.items(), key=lambda item: item[1], reverse=True)
        return PoseGestureResult(gestures=gestures, features=features, scores=scores)

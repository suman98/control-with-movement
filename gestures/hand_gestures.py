"""Hand gesture recognition.

Two stages, deliberately separated:

1. :func:`extract_features` turns 21 raw landmarks into scale- and
   rotation-tolerant :class:`HandFeatures` (finger extension scores, pinch
   ratio, palm orientation, pointing direction).
2. A list of small :class:`GestureDetector` objects each score those features
   and return a confidence in ``[0, 1]``.

Adding a gesture means adding one detector (or one YAML entry) - nothing else
in the codebase changes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from vision.hand_tracker import (
    FINGERS,
    INDEX_MCP,
    INDEX_TIP,
    MCPS,
    MIDDLE_MCP,
    MIDDLE_TIP,
    PIPS,
    PINKY_MCP,
    THUMB_IP,
    THUMB_MCP,
    THUMB_TIP,
    TIPS,
    WRIST,
    HandObservation,
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _clamp01(value: float) -> float:
    return 0.0 if value < 0.0 else (1.0 if value > 1.0 else value)


def _ramp(value: float, low: float, high: float) -> float:
    """Linear 0..1 ramp between ``low`` and ``high`` (smoothstep-ish, cheap)."""
    if high <= low:
        return 1.0 if value >= high else 0.0
    return _clamp01((value - low) / (high - low))


def _unit(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-9 else np.zeros_like(vec)


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Angle ABC in degrees."""
    v1, v2 = _unit(a - b), _unit(c - b)
    dot = float(np.clip(np.dot(v1, v2), -1.0, 1.0))
    return math.degrees(math.acos(dot))


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return float(sum(values) / len(values)) if values else 0.0


@dataclass
class HandFeatureConfig:
    extension_low: float = 1.02
    extension_high: float = 1.32
    extension_threshold: float = 0.55
    thumb_angle_low: float = 120.0
    thumb_angle_high: float = 162.0
    pinch_close: float = 0.42
    pinch_open: float = 0.62
    point_axis_ratio: float = 1.4


@dataclass
class HandFeatures:
    """Semantic, scale-invariant description of one hand."""

    observation: HandObservation
    config: HandFeatureConfig
    extension: Dict[str, float]         # finger -> 0..1 straightness score
    extended: Dict[str, bool]           # finger -> boolean, thresholded
    scale: float                        # palm width, used to normalise distances
    pinch_ratio: float                  # |thumb_tip - index_tip| / scale
    middle_pinch_ratio: float
    palm_normal: np.ndarray             # 3D, +z points away from the camera
    facing_camera: float                # 0..1, 1 = palm towards the camera
    palm_direction: np.ndarray          # 2D unit vector wrist -> middle MCP
    index_direction: np.ndarray         # 2D unit vector index MCP -> tip
    thumb_direction: np.ndarray         # 2D unit vector thumb MCP -> tip
    spread: float                       # index/middle tip separation / scale
    handedness: str = "right"
    index_tip: np.ndarray = field(default_factory=lambda: np.zeros(2, np.float32))
    wrist: np.ndarray = field(default_factory=lambda: np.zeros(2, np.float32))

    @property
    def n_extended(self) -> int:
        return sum(1 for value in self.extended.values() if value)

    @property
    def is_pinched(self) -> bool:
        return self.pinch_ratio < self.config.pinch_close

    def extension_of(self, finger: str) -> float:
        return self.extension.get(finger, 0.0)


def extract_features(
    observation: HandObservation, config: Optional[HandFeatureConfig] = None
) -> HandFeatures:
    """Convert raw landmarks into :class:`HandFeatures`."""
    cfg = config or HandFeatureConfig()
    lms = observation.landmarks
    wrist = lms[WRIST]

    # Palm width is a robust scale reference: it barely changes with finger pose.
    scale = float(np.linalg.norm(lms[INDEX_MCP][:2] - lms[PINKY_MCP][:2]))
    scale = max(scale, 1e-4)

    extension: Dict[str, float] = {}
    for finger in FINGERS:
        if finger == "thumb":
            # Distance-from-wrist is unreliable for the thumb; use joint angles
            # plus how far the tip has moved away from the index knuckle.
            straightness = _ramp(
                _mean(
                    (
                        _angle(lms[THUMB_MCP][:2], lms[THUMB_IP][:2], lms[THUMB_TIP][:2]),
                        _angle(lms[1][:2], lms[THUMB_MCP][:2], lms[THUMB_IP][:2]),
                    )
                ),
                cfg.thumb_angle_low,
                cfg.thumb_angle_high,
            )
            spread_out = _ramp(
                float(np.linalg.norm(lms[THUMB_TIP][:2] - lms[INDEX_MCP][:2])) / scale,
                0.55,
                1.05,
            )
            extension[finger] = _clamp01(0.55 * straightness + 0.45 * spread_out)
            continue

        tip_d = float(np.linalg.norm(lms[TIPS[finger]][:2] - wrist[:2]))
        pip_d = float(np.linalg.norm(lms[PIPS[finger]][:2] - wrist[:2]))
        ratio = tip_d / max(pip_d, 1e-6)
        extension[finger] = _ramp(ratio, cfg.extension_low, cfg.extension_high)

    extended = {f: extension[f] >= cfg.extension_threshold for f in FINGERS}

    pinch_ratio = float(np.linalg.norm(lms[THUMB_TIP][:2] - lms[INDEX_TIP][:2])) / scale
    middle_pinch = float(np.linalg.norm(lms[THUMB_TIP][:2] - lms[MIDDLE_TIP][:2])) / scale

    # Palm plane normal from two independent palm vectors.
    v1 = lms[INDEX_MCP] - wrist
    v2 = lms[PINKY_MCP] - wrist
    normal = np.cross(v1, v2)
    if observation.handedness == "left":
        normal = -normal
    normal = _unit(normal)
    facing = _clamp01(0.5 - float(normal[2]) * 2.0)

    palm_direction = _unit((lms[MIDDLE_MCP][:2] - wrist[:2]).astype(np.float32))
    index_direction = _unit((lms[INDEX_TIP][:2] - lms[INDEX_MCP][:2]).astype(np.float32))
    thumb_direction = _unit((lms[THUMB_TIP][:2] - lms[THUMB_MCP][:2]).astype(np.float32))
    spread = float(np.linalg.norm(lms[INDEX_TIP][:2] - lms[MIDDLE_TIP][:2])) / scale

    return HandFeatures(
        observation=observation,
        config=cfg,
        extension=extension,
        extended=extended,
        scale=scale,
        pinch_ratio=pinch_ratio,
        middle_pinch_ratio=middle_pinch,
        palm_normal=normal,
        facing_camera=facing,
        palm_direction=palm_direction,
        index_direction=index_direction,
        thumb_direction=thumb_direction,
        spread=spread,
        handedness=observation.handedness,
        index_tip=lms[INDEX_TIP][:2].astype(np.float32),
        wrist=wrist[:2].astype(np.float32),
    )


# ---------------------------------------------------------------------------
# detectors
# ---------------------------------------------------------------------------

class GestureDetector:
    """Base class for a hand gesture detector.

    Subclasses implement :meth:`detect` and return a confidence in ``[0, 1]``.
    ``priority`` breaks ties between overlapping gestures (e.g. OK vs pinch).
    """

    name: str = "unnamed"
    priority: float = 0.0

    def detect(self, features: HandFeatures) -> float:  # pragma: no cover - abstract
        raise NotImplementedError

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return f"<{type(self).__name__} {self.name}>"


class FingerPatternDetector(GestureDetector):
    """Generic detector driven by a required finger pattern.

    ``pattern`` maps a finger name to ``True`` (must be extended), ``False``
    (must be folded) or ``None`` (don't care). This powers most built-in
    gestures *and* every user-defined gesture from ``custom_gestures:``.
    """

    def __init__(
        self,
        name: str,
        pattern: Dict[str, Optional[bool]],
        pinched: Optional[bool] = None,
        priority: float = 0.0,
    ) -> None:
        self.name = name
        self.pattern = {f: pattern.get(f) for f in FINGERS}
        self.pinched = pinched
        self.priority = priority

    def detect(self, features: HandFeatures) -> float:
        scores: List[float] = []
        for finger, want in self.pattern.items():
            if want is None:
                continue
            value = features.extension_of(finger)
            scores.append(value if want else 1.0 - value)
        if self.pinched is not None:
            cfg = features.config
            pinch_score = 1.0 - _ramp(features.pinch_ratio, cfg.pinch_close, cfg.pinch_open)
            scores.append(pinch_score if self.pinched else 1.0 - pinch_score)
        if not scores:
            return 0.0
        # The weakest condition dominates: all conditions must hold.
        return float(min(scores) * 0.4 + _mean(scores) * 0.6)


class ThumbDirectionDetector(FingerPatternDetector):
    """Thumb up / thumb down: a fist plus a vertically pointing thumb."""

    def __init__(self, name: str, up: bool) -> None:
        super().__init__(
            name,
            {"thumb": True, "index": False, "middle": False, "ring": False, "pinky": False},
            priority=0.15,
        )
        self.up = up

    def detect(self, features: HandFeatures) -> float:
        base = super().detect(features)
        if base <= 0.0:
            return 0.0
        # Image y grows downwards, so "up" is a negative y component.
        vertical = -float(features.thumb_direction[1]) if self.up else float(
            features.thumb_direction[1]
        )
        direction = _ramp(vertical, 0.35, 0.80)
        return float(base * (0.35 + 0.65 * direction))


class PointingDetector(FingerPatternDetector):
    """Index finger out, everything else folded, optionally with a direction."""

    def __init__(self, name: str, axis: Optional[str] = None, sign: float = 1.0) -> None:
        super().__init__(
            name,
            {"index": True, "middle": False, "ring": False, "pinky": False},
            priority=0.1 if axis else 0.0,
        )
        self.axis = axis          # None | "x" | "y"
        self.sign = sign

    def detect(self, features: HandFeatures) -> float:
        base = super().detect(features)
        if base <= 0.0:
            return 0.0
        # An index finger curled onto the thumb is a pinch, not a point.
        cfg = features.config
        base *= _ramp(features.pinch_ratio, cfg.pinch_close, cfg.pinch_open)
        if base <= 0.0:
            return 0.0
        if self.axis is None:
            return base
        dx, dy = float(features.index_direction[0]), float(features.index_direction[1])
        if self.axis == "x":
            main, other = dx * self.sign, abs(dy)
        else:
            main, other = dy * self.sign, abs(dx)
        if main <= 0.0:
            return 0.0
        dominance = main / max(other * features.config.point_axis_ratio, 1e-6)
        return float(base * _ramp(min(dominance, 2.0), 0.6, 1.2))


class PeaceDetector(FingerPatternDetector):
    """V sign: index + middle extended and visibly separated."""

    def __init__(self) -> None:
        super().__init__(
            "peace",
            {"index": True, "middle": True, "ring": False, "pinky": False},
            priority=0.1,
        )

    def detect(self, features: HandFeatures) -> float:
        base = super().detect(features)
        if base <= 0.0:
            return 0.0
        return float(base * (0.5 + 0.5 * _ramp(features.spread, 0.25, 0.55)))


class PinchDetector(GestureDetector):
    """Thumb and index tips touching, other fingers unconstrained."""

    name = "pinch"
    priority = 0.15

    def detect(self, features: HandFeatures) -> float:
        cfg = features.config
        closeness = 1.0 - _ramp(features.pinch_ratio, cfg.pinch_close, cfg.pinch_open)
        if closeness <= 0.0:
            return 0.0
        # Require a reasonably open hand so a fist is not read as a pinch.
        openness = _mean(features.extension_of(f) for f in ("middle", "ring", "pinky"))
        return float(closeness * (0.45 + 0.55 * _ramp(openness, 0.15, 0.6)))


class OkSignDetector(GestureDetector):
    """OK: pinched thumb+index with the other three fingers extended."""

    name = "ok_sign"
    priority = 0.3

    def detect(self, features: HandFeatures) -> float:
        cfg = features.config
        closeness = 1.0 - _ramp(features.pinch_ratio, cfg.pinch_close, cfg.pinch_open)
        if closeness <= 0.0:
            return 0.0
        others = [features.extension_of(f) for f in ("middle", "ring", "pinky")]
        return float(closeness * (min(others) * 0.4 + _mean(others) * 0.6))


def build_default_detectors() -> List[GestureDetector]:
    """The built-in gesture vocabulary."""
    return [
        FingerPatternDetector(
            "open_palm",
            {f: True for f in FINGERS},
            priority=0.1,
        ),
        FingerPatternDetector(
            "fist",
            {f: False for f in FINGERS},
            priority=0.05,
        ),
        ThumbDirectionDetector("thumb_up", up=True),
        ThumbDirectionDetector("thumb_down", up=False),
        PointingDetector("pointing"),
        PointingDetector("point_left", axis="x", sign=-1.0),
        PointingDetector("point_right", axis="x", sign=1.0),
        PointingDetector("point_up", axis="y", sign=-1.0),
        PointingDetector("point_down", axis="y", sign=1.0),
        PeaceDetector(),
        PinchDetector(),
        OkSignDetector(),
        FingerPatternDetector(
            "three_fingers",
            {"index": True, "middle": True, "ring": True, "pinky": False, "thumb": None},
            priority=0.05,
        ),
        FingerPatternDetector(
            "four_fingers",
            {"index": True, "middle": True, "ring": True, "pinky": True, "thumb": False},
            priority=0.05,
        ),
    ]


def build_custom_detectors(spec: Optional[Dict[str, dict]]) -> List[GestureDetector]:
    """Build detectors from the ``custom_gestures:`` config block."""
    detectors: List[GestureDetector] = []
    for name, entry in (spec or {}).items():
        entry = entry or {}
        pattern: Dict[str, Optional[bool]] = {}
        for finger in entry.get("extended", []) or []:
            pattern[str(finger).lower()] = True
        for finger in entry.get("folded", []) or []:
            pattern[str(finger).lower()] = False
        for finger in entry.get("any", []) or []:
            pattern[str(finger).lower()] = None
        unknown = set(pattern) - set(FINGERS)
        if unknown:
            raise ValueError(
                f"custom_gestures.{name}: unknown finger(s) {sorted(unknown)}; "
                f"valid names are {list(FINGERS)}"
            )
        detectors.append(
            FingerPatternDetector(
                str(name).lower(),
                pattern,
                pinched=entry.get("pinched"),
                priority=float(entry.get("priority", 0.2)),
            )
        )
    return detectors


@dataclass
class HandGestureResult:
    """Best gesture for one hand, plus the features that produced it."""

    gesture: Optional[str]
    confidence: float
    features: HandFeatures
    scores: Dict[str, float] = field(default_factory=dict)


class HandGestureRecognizer:
    """Runs every detector over every hand and keeps the best match per hand."""

    def __init__(
        self,
        detectors: Optional[Sequence[GestureDetector]] = None,
        feature_config: Optional[HandFeatureConfig] = None,
        min_confidence: float = 0.6,
    ) -> None:
        self.detectors: List[GestureDetector] = list(
            detectors if detectors is not None else build_default_detectors()
        )
        self.feature_config = feature_config or HandFeatureConfig()
        self.min_confidence = min_confidence

    def add_detector(self, detector: GestureDetector) -> None:
        """Register an extra detector at runtime (plugin friendly)."""
        self.detectors.append(detector)

    def recognize(self, observations: Sequence[HandObservation]) -> List[HandGestureResult]:
        results: List[HandGestureResult] = []
        for observation in observations:
            features = extract_features(observation, self.feature_config)
            results.append(self.recognize_features(features))
        return results

    def recognize_features(self, features: HandFeatures) -> HandGestureResult:
        scores: Dict[str, float] = {}
        best_name: Optional[str] = None
        best_conf = 0.0
        best_rank = -1.0
        for detector in self.detectors:
            confidence = float(detector.detect(features))
            if confidence <= 0.0:
                continue
            scores[detector.name] = confidence
            if confidence < self.min_confidence:
                continue
            rank = confidence + detector.priority
            if rank > best_rank:
                best_rank, best_name, best_conf = rank, detector.name, confidence
        return HandGestureResult(
            gesture=best_name, confidence=best_conf, features=features, scores=scores
        )

"""Gesture engine: raw detections -> debounced, semantic gesture *events*.

Detectors answer "what does this frame look like?". The engine answers
"did the user actually *do* something?" by adding:

* confidence thresholding (global and per gesture)
* temporal smoothing (EMA over confidence)
* a minimum hold duration before a gesture fires
* cooldowns so a held pose does not spam key presses
* a release grace period (debounce) against single-frame dropouts
* optional auto-repeat while a gesture is held

The output is a stream of :class:`GestureEvent` objects with a START / HOLD /
REPEAT / END phase, which is exactly what the action layer needs to implement
taps, holds and drags.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from gestures.hand_gestures import (
    HandFeatureConfig,
    HandFeatures,
    HandGestureRecognizer,
    HandGestureResult,
)
from gestures.pose_gestures import PoseGestureRecognizer, PoseGestureResult
from vision.hand_tracker import HandObservation
from vision.pose_tracker import PoseObservation


class Gesture(str, Enum):
    """Canonical gesture names.

    Inherits from ``str`` so ``Gesture.FIST == "fist"`` and config lookups by
    plain string keep working. Custom gestures are plain strings and need no
    enum member.
    """

    # hand
    OPEN_PALM = "open_palm"
    FIST = "fist"
    THUMB_UP = "thumb_up"
    THUMB_DOWN = "thumb_down"
    POINTING = "pointing"
    POINT_LEFT = "point_left"
    POINT_RIGHT = "point_right"
    POINT_UP = "point_up"
    POINT_DOWN = "point_down"
    PEACE = "peace"
    PINCH = "pinch"
    OK_SIGN = "ok_sign"
    THREE_FINGERS = "three_fingers"
    FOUR_FINGERS = "four_fingers"
    # body
    LEFT_HAND_RAISED = "left_hand_raised"
    RIGHT_HAND_RAISED = "right_hand_raised"
    BOTH_HANDS_RAISED = "both_hands_raised"
    LEAN_LEFT = "lean_left"
    LEAN_RIGHT = "lean_right"
    CROUCH = "crouch"
    STANDING = "standing"
    JUMP = "jump"
    ARM_MOVEMENT = "arm_movement"

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return self.value


class GesturePhase(str, Enum):
    START = "start"     # gesture became active -> tap / press
    HOLD = "hold"       # still active
    REPEAT = "repeat"   # auto-repeat tick while active
    END = "end"         # gesture released -> key up / mouse up


class GestureSource(str, Enum):
    HAND = "hand"
    POSE = "pose"


@dataclass
class GestureEvent:
    gesture: str
    phase: GesturePhase
    confidence: float
    source: GestureSource
    timestamp: float
    hand: Optional[str] = None                 # "left" / "right" for hand gestures
    meta: Dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return f"{self.gesture}:{self.phase.value}({self.confidence:.2f})"


@dataclass
class EngineConfig:
    min_confidence: float = 0.62
    smoothing_alpha: float = 0.5
    min_duration: float = 0.15
    cooldown: float = 0.60
    release_grace: float = 0.12
    repeat_interval: float = 0.0


@dataclass
class _Track:
    """Per-gesture temporal state."""

    gesture: str
    source: GestureSource
    confidence: float = 0.0
    first_seen: float = 0.0
    last_seen: float = 0.0
    active: bool = False
    started_at: float = 0.0
    ended_at: float = -1e9
    last_repeat: float = 0.0
    hand: Optional[str] = None


class GestureEngine:
    """Converts landmark observations into debounced gesture events."""

    def __init__(
        self,
        hand_recognizer: Optional[HandGestureRecognizer] = None,
        pose_recognizer: Optional[PoseGestureRecognizer] = None,
        config: Optional[EngineConfig] = None,
        overrides: Optional[Mapping[str, Mapping[str, Any]]] = None,
    ) -> None:
        self.config = config or EngineConfig()
        self.hand_recognizer = hand_recognizer or HandGestureRecognizer(
            min_confidence=self.config.min_confidence * 0.8
        )
        self.pose_recognizer = pose_recognizer or PoseGestureRecognizer(
            min_confidence=self.config.min_confidence * 0.8
        )
        self.overrides: Dict[str, Dict[str, Any]] = {
            str(k).lower(): dict(v or {}) for k, v in (overrides or {}).items()
        }
        self._tracks: Dict[str, _Track] = {}
        self.suppressed: set = set()

        # Last-frame diagnostics, consumed by the overlay.
        self.last_hand_results: List[HandGestureResult] = []
        self.last_pose_result: PoseGestureResult = PoseGestureResult()
        self.active_gestures: Dict[str, float] = {}

    # -- configuration -----------------------------------------------------
    def option(self, gesture: str, key: str, default: Any) -> Any:
        """Per-gesture override, falling back to the global engine config."""
        override = self.overrides.get(gesture.lower(), {})
        if key in override and override[key] is not None:
            return override[key]
        return default

    def suppress(self, gestures: Iterable[str]) -> None:
        """Ignore these gestures entirely (used when a mode owns them)."""
        self.suppressed = {str(g).lower() for g in gestures}

    def reset(self, now: Optional[float] = None) -> List[GestureEvent]:
        """Release everything (mode switch, panic stop). Returns END events."""
        now = time.perf_counter() if now is None else now
        events: List[GestureEvent] = []
        for track in self._tracks.values():
            if track.active:
                track.active = False
                track.ended_at = now
                events.append(
                    GestureEvent(
                        gesture=track.gesture,
                        phase=GesturePhase.END,
                        confidence=track.confidence,
                        source=track.source,
                        timestamp=now,
                        hand=track.hand,
                    )
                )
        self._tracks.clear()
        self.active_gestures.clear()
        self.pose_recognizer.reset()
        return events

    # -- main entry point --------------------------------------------------
    def update(
        self,
        hands: Optional[Sequence[HandObservation]] = None,
        pose: Optional[PoseObservation] = None,
        hand_features: Optional[Sequence[HandFeatures]] = None,
        now: Optional[float] = None,
    ) -> List[GestureEvent]:
        """Feed one frame of observations, get back the events it produced.

        ``hand_features`` lets the caller reuse features it already computed
        (the virtual mouse needs them too) instead of recomputing per frame.
        """
        now = time.perf_counter() if now is None else now
        candidates: Dict[str, Tuple[float, GestureSource, Optional[str]]] = {}

        # --- hands --------------------------------------------------------
        self.last_hand_results = []
        if hand_features is not None:
            self.last_hand_results = [
                self.hand_recognizer.recognize_features(f) for f in hand_features
            ]
        elif hands:
            self.last_hand_results = self.hand_recognizer.recognize(hands)

        for result in self.last_hand_results:
            if not result.gesture:
                continue
            name = result.gesture.lower()
            previous = candidates.get(name)
            if previous is None or result.confidence > previous[0]:
                candidates[name] = (
                    result.confidence,
                    GestureSource.HAND,
                    result.features.handedness,
                )

        # --- pose ---------------------------------------------------------
        if pose is not None:
            self.last_pose_result = self.pose_recognizer.recognize(pose, now=now)
            for name, confidence in self.last_pose_result.gestures:
                name = name.lower()
                previous = candidates.get(name)
                if previous is None or confidence > previous[0]:
                    candidates[name] = (confidence, GestureSource.POSE, None)
        else:
            self.last_pose_result = PoseGestureResult()

        for name in self.suppressed:
            candidates.pop(name, None)

        return self._advance(candidates, now)

    # -- state machine -----------------------------------------------------
    def _advance(
        self,
        candidates: Mapping[str, Tuple[float, GestureSource, Optional[str]]],
        now: float,
    ) -> List[GestureEvent]:
        cfg = self.config
        events: List[GestureEvent] = []
        alpha = float(cfg.smoothing_alpha)

        # 1) update or create a track for everything seen this frame
        for name, (confidence, source, hand) in candidates.items():
            track = self._tracks.get(name)
            if track is None:
                track = _Track(gesture=name, source=source, first_seen=now)
                track.confidence = confidence
                self._tracks[name] = track
            else:
                # Re-arm the track if it went away for longer than the grace period.
                grace = float(self.option(name, "release_grace", cfg.release_grace))
                if not track.active and (now - track.last_seen) > grace:
                    track.first_seen = now
                track.confidence += alpha * (confidence - track.confidence)
            track.last_seen = now
            track.source = source
            track.hand = hand

        # 2) decay tracks that were not seen, and release the expired ones
        for name, track in list(self._tracks.items()):
            if name in candidates:
                continue
            grace = float(self.option(name, "release_grace", cfg.release_grace))
            if (now - track.last_seen) <= grace:
                continue                      # debounce: tolerate short dropouts
            if track.active:
                track.active = False
                track.ended_at = now
                events.append(
                    GestureEvent(
                        gesture=name,
                        phase=GesturePhase.END,
                        confidence=track.confidence,
                        source=track.source,
                        timestamp=now,
                        hand=track.hand,
                    )
                )
            if (now - track.last_seen) > max(grace, cfg.cooldown) + 2.0:
                self._tracks.pop(name, None)  # forget stale tracks

        # 3) activation / hold / repeat
        for name, track in self._tracks.items():
            if name not in candidates:
                continue
            min_conf = float(self.option(name, "min_confidence", cfg.min_confidence))
            min_duration = float(self.option(name, "min_duration", cfg.min_duration))
            cooldown = float(self.option(name, "cooldown", cfg.cooldown))
            repeat = float(self.option(name, "repeat_interval", cfg.repeat_interval))

            if not track.active:
                held_long_enough = (now - track.first_seen) >= min_duration
                cooled_down = (now - track.ended_at) >= cooldown
                if track.confidence >= min_conf and held_long_enough and cooled_down:
                    track.active = True
                    track.started_at = now
                    track.last_repeat = now
                    events.append(
                        GestureEvent(
                            gesture=name,
                            phase=GesturePhase.START,
                            confidence=track.confidence,
                            source=track.source,
                            timestamp=now,
                            hand=track.hand,
                        )
                    )
                continue

            events.append(
                GestureEvent(
                    gesture=name,
                    phase=GesturePhase.HOLD,
                    confidence=track.confidence,
                    source=track.source,
                    timestamp=now,
                    hand=track.hand,
                    meta={"held_for": now - track.started_at},
                )
            )
            if repeat > 0.0 and (now - track.last_repeat) >= repeat:
                track.last_repeat = now
                events.append(
                    GestureEvent(
                        gesture=name,
                        phase=GesturePhase.REPEAT,
                        confidence=track.confidence,
                        source=track.source,
                        timestamp=now,
                        hand=track.hand,
                    )
                )

        self.active_gestures = {
            name: track.confidence for name, track in self._tracks.items() if track.active
        }
        return events

    # -- introspection -----------------------------------------------------
    @property
    def primary_gesture(self) -> Tuple[Optional[str], float]:
        """Highest-confidence active gesture, for the overlay."""
        if not self.active_gestures:
            return None, 0.0
        name = max(self.active_gestures, key=lambda k: self.active_gestures[k])
        return name, self.active_gestures[name]

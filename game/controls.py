"""Input sources for the runner.

Both sources speak the same language - :class:`~game.world.Command` - and both
are driven by the *same* config file, so remapping a key in
``config/subway_surfers.json`` changes the game as well as the gesture output.

* :class:`KeyboardSource` reads arrow keys. This is what VisionControl feeds
  when it runs as a separate process: it presses real arrow keys via pynput and
  the game receives them like any other application.
* :class:`VisionSource` runs the camera and the gesture engine *inside* the
  game process and converts gesture events straight into commands. No OS input
  is generated, so it needs no accessibility permission.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence

from game.world import Command

logger = logging.getLogger(__name__)

# Config key name -> game command. The single translation table used by both
# input paths; this is what makes the game "run on" the gesture config.
KEY_COMMANDS: Dict[str, Command] = {
    "left": Command.LANE_LEFT,
    "right": Command.LANE_RIGHT,
    "up": Command.JUMP,
    "down": Command.DUCK,
    "space": Command.HOVERBOARD,
}


def commands_from_spec(spec: Mapping[str, Any]) -> List[Command]:
    """Read the key(s) an action config sends and translate them to commands.

    Handles ``key_press``/``key_hold`` (``key:``) and ``sequence``/``hotkey``
    (``keys:``), so a diagonal jump mapped to ``["left", "up"]`` produces a
    lane change followed by a jump - exactly what the real key stream does.
    """
    action = str(spec.get("action", "none")).lower()
    if action in ("none", "mode", "toggle", "enable", "disable"):
        return []
    raw: Sequence[Any]
    if spec.get("key") is not None:
        raw = [spec["key"]]
    else:
        raw = spec.get("keys") or []
    return [KEY_COMMANDS[str(k).lower()] for k in raw if str(k).lower() in KEY_COMMANDS]


class InputSource:
    """Base class: poll once per frame for the commands since the last call."""

    name = "input"

    def poll(self) -> List[Command]:  # pragma: no cover - abstract
        raise NotImplementedError

    def status(self) -> str:
        return ""

    def close(self) -> None:
        pass


class KeyboardSource(InputSource):
    """Arrow keys, from pygame key events.

    Deliberately event-driven (``KEYDOWN``) rather than polling held keys:
    VisionControl taps each key for a few milliseconds, which a
    ``key.get_pressed()`` style loop would miss almost every time.
    """

    name = "keyboard"

    def __init__(self, key_map: Optional[Mapping[str, Command]] = None) -> None:
        self.key_map = dict(key_map or KEY_COMMANDS)
        self._pending: List[Command] = []

    def feed_key(self, key_name: str) -> Optional[Command]:
        """Called by the game loop for every pygame KEYDOWN."""
        command = self.key_map.get(str(key_name).lower())
        if command is not None:
            self._pending.append(command)
        return command

    def poll(self) -> List[Command]:
        pending, self._pending = self._pending, []
        return pending

    def status(self) -> str:
        return "arrow keys"


class VisionSource(InputSource):
    """Camera + MediaPipe + gesture engine, in-process, on a worker thread.

    Reuses the exact same ``vision`` and ``gestures`` modules as ``main.py``;
    only the ``actions`` layer is skipped, because the game consumes the
    gestures directly instead of having them replayed as OS key events.
    """

    name = "vision"

    def __init__(self, config: Mapping[str, Any], preview: bool = True) -> None:
        # Imported lazily so `--keyboard` play needs neither camera nor models.
        import cv2  # noqa: F401  (kept local: heavy import)
        from config_loader import build, resolve_tristate, section
        from gestures.gesture_engine import EngineConfig, GestureEngine
        from gestures.hand_gestures import (
            HandFeatureConfig,
            HandGestureRecognizer,
            build_custom_detectors,
            build_default_detectors,
        )
        from gestures.pose_gestures import PoseFeatureConfig, PoseGestureRecognizer
        from vision.camera import Camera, CameraConfig
        from vision.hand_tracker import HandTracker, HandTrackerConfig
        from vision.pose_tracker import PoseTracker, PoseTrackerConfig

        self._cv2 = cv2
        self.config = dict(config)
        self.preview = preview
        self.mappings = {
            str(name).lower(): dict(spec or {})
            for name, spec in (config.get("gestures") or {}).items()
        }

        app_cfg = section(config, "app")
        mp_cfg = section(config, "mediapipe")
        camera_cfg = section(config, "camera")
        flip = bool(camera_cfg.get("flip_horizontal", True))
        mirror_sides = resolve_tristate(mp_cfg.get("mirror_sides", "auto"), flip)
        mirror_hands = resolve_tristate(mp_cfg.get("mirror_handedness", "auto"), not flip)

        self.mode = str(app_cfg.get("start_mode", "BODY_CONTROL")).upper()
        self.use_pose = self.mode != "HAND_CONTROL"

        models_cfg = section(mp_cfg, "models")
        tracker_cfg = section(mp_cfg, "pose" if self.use_pose else "hands")
        tracker_cfg.setdefault("model_dir", models_cfg.get("dir"))
        tracker_cfg.setdefault("allow_download", models_cfg.get("allow_download", True))
        tracker_cfg.setdefault(
            "model_path",
            models_cfg.get("pose_landmarker" if self.use_pose else "hand_landmarker"),
        )

        self.camera = Camera(build(CameraConfig, camera_cfg))
        if self.use_pose:
            self.tracker: Any = PoseTracker(build(PoseTrackerConfig, tracker_cfg))
        else:
            self.tracker = HandTracker(
                build(HandTrackerConfig, tracker_cfg), swap_handedness=mirror_hands
            )

        engine_cfg = build(EngineConfig, section(config, "engine"))
        detectors = build_default_detectors()
        detectors.extend(build_custom_detectors(config.get("custom_gestures")))
        self.engine = GestureEngine(
            hand_recognizer=HandGestureRecognizer(
                detectors=detectors,
                feature_config=build(HandFeatureConfig, section(config, "hand")),
                min_confidence=engine_cfg.min_confidence * 0.8,
            ),
            pose_recognizer=PoseGestureRecognizer(
                feature_config=build(PoseFeatureConfig, section(config, "pose")),
                min_confidence=engine_cfg.min_confidence * 0.8,
                swap_sides=mirror_sides,
            ),
            config=engine_cfg,
            overrides=self.mappings,
        )

        self._queue: "queue.Queue[Command]" = queue.Queue()
        self._frame_lock = threading.Lock()
        self._frame = None
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._gesture = "-"
        self._confidence = 0.0
        self._fps = 0.0
        self._error: Optional[str] = None

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> "VisionSource":
        self.camera.open()
        self.tracker.open()
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="vision", daemon=True)
        self._thread.start()
        return self

    def close(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
        self.tracker.close()
        self.camera.close()

    # -- worker ------------------------------------------------------------
    def _loop(self) -> None:
        from gestures.gesture_engine import GesturePhase
        from vision.hand_tracker import HAND_CONNECTIONS
        from vision.pose_tracker import POSE_CONNECTIONS
        from ui.overlay import draw_landmarks

        cv2 = self._cv2
        last = time.perf_counter()
        while self._running:
            ok, frame = self.camera.read()
            if not ok or frame is None:
                time.sleep(0.005)
                continue
            now = time.perf_counter()
            self._fps = 0.9 * self._fps + 0.1 / max(now - last, 1e-6)
            last = now

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            try:
                if self.use_pose:
                    observation = self.tracker.process(rgb, now=now)
                    events = self.engine.update(pose=observation, now=now)
                    if self.preview and observation is not None:
                        draw_landmarks(
                            frame, observation.landmarks, POSE_CONNECTIONS,
                            point_color=(80, 200, 255), radius=3, min_visibility=0.4,
                        )
                else:
                    observation = self.tracker.process(rgb, now=now)
                    events = self.engine.update(hands=observation, now=now)
                    if self.preview:
                        for hand in observation:
                            draw_landmarks(frame, hand.landmarks, HAND_CONNECTIONS)
            except Exception as exc:  # keep the game alive if a frame fails
                self._error = str(exc)
                logger.exception("Vision frame failed")
                continue

            for event in events:
                if event.phase not in (GesturePhase.START, GesturePhase.REPEAT):
                    continue
                spec = self.mappings.get(event.gesture)
                if not spec:
                    continue
                for command in commands_from_spec(spec):
                    self._queue.put(command)
                self._gesture = str(spec.get("label") or event.gesture)
                self._confidence = float(event.confidence)

            if self.preview:
                with self._frame_lock:
                    self._frame = frame

    # -- consumer ----------------------------------------------------------
    def poll(self) -> List[Command]:
        commands: List[Command] = []
        while True:
            try:
                commands.append(self._queue.get_nowait())
            except queue.Empty:
                return commands

    def latest_frame(self):
        with self._frame_lock:
            return self._frame

    def status(self) -> str:
        if self._error:
            return f"vision error: {self._error}"
        return f"{self.mode.replace('_', ' ').lower()}  {self._fps:.0f} fps"

    @property
    def gesture(self) -> str:
        return self._gesture

    @property
    def confidence(self) -> float:
        return self._confidence

#!/usr/bin/env python3
"""VisionControl - webcam gestures to keyboard and mouse input.

    python main.py                       # hand control, overlay on
    python main.py --mode MOUSE_CONTROL  # virtual mouse
    python main.py --profile gaming      # alternative mapping profile
    python main.py --dry-run             # recognise but generate no input

Everything runs locally: OpenCV grabs frames, MediaPipe extracts landmarks,
the gesture engine debounces them into events and pynput replays them as
input. No network calls, no frames leave the machine.
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import time
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence

import cv2

from actions.action_manager import ActionManager
from actions.keyboard import KeyboardController
from actions.mouse import MouseConfig, MouseController, VirtualMouse
from config_loader import build, load_config, resolve_tristate, section
from gestures.gesture_engine import EngineConfig, GestureEngine
from gestures.hand_gestures import (
    HandFeatureConfig,
    HandGestureRecognizer,
    build_custom_detectors,
    build_default_detectors,
    extract_features,
)
from gestures.pose_gestures import PoseFeatureConfig, PoseGestureRecognizer
from ui.overlay import Overlay, OverlayConfig, OverlayState
from vision.camera import Camera, CameraConfig, CameraError, FPSCounter
from vision.models import ModelError
from vision.hand_tracker import HandTracker, HandTrackerConfig
from vision.pose_tracker import PoseTracker, PoseTrackerConfig

logger = logging.getLogger("visioncontrol")


class Mode(str, Enum):
    DISABLED = "DISABLED"
    HAND_CONTROL = "HAND_CONTROL"
    BODY_CONTROL = "BODY_CONTROL"
    MOUSE_CONTROL = "MOUSE_CONTROL"

    @classmethod
    def parse(cls, value: str) -> "Mode":
        try:
            return cls(str(value).strip().upper())
        except ValueError as exc:
            raise ValueError(
                f"Unknown mode {value!r}. Valid modes: {[m.value for m in cls]}"
            ) from exc


def _key_code(name: str) -> int:
    """Map a hotkey name from the config to a ``cv2.waitKey`` code."""
    token = str(name).strip().lower()
    specials = {"esc": 27, "escape": 27, "space": 32, "tab": 9, "enter": 13, "return": 13}
    if token in specials:
        return specials[token]
    return ord(token[0]) if token else -1


class VisionControlApp:
    """Owns the pipeline and the main loop. Wiring only - no gesture logic."""

    def __init__(self, config: Dict[str, Any], dry_run: bool = False) -> None:
        self.config = config
        self.dry_run = dry_run
        self.running = False

        app_cfg = section(config, "app")
        mp_cfg = section(config, "mediapipe")
        camera_cfg = section(config, "camera")

        self.camera = Camera(build(CameraConfig, camera_cfg))
        self.flip = bool(camera_cfg.get("flip_horizontal", True))
        # Mirrored frames swap MediaPipe's left/right labels; undo that so all
        # gesture names are from the user's point of view.
        self.mirror_sides = resolve_tristate(mp_cfg.get("mirror_sides", "auto"), self.flip)
        # MediaPipe reports handedness assuming a mirrored (selfie) frame, so the
        # swap is needed only when the frame is NOT mirrored.
        self.mirror_handedness = resolve_tristate(
            mp_cfg.get("mirror_handedness", "auto"), not self.flip
        )
        self.detect_every_n = max(1, int(mp_cfg.get("detect_every_n", 1)))

        models_cfg = section(mp_cfg, "models")
        hands_cfg = section(mp_cfg, "hands")
        pose_cfg = section(mp_cfg, "pose")
        for target in (hands_cfg, pose_cfg):
            target.setdefault("model_dir", models_cfg.get("dir"))
            target.setdefault("allow_download", models_cfg.get("allow_download", True))
        hands_cfg.setdefault("model_path", models_cfg.get("hand_landmarker"))
        pose_cfg.setdefault("model_path", models_cfg.get("pose_landmarker"))
        self._hand_tracker_config = build(HandTrackerConfig, hands_cfg)
        self._pose_tracker_config = build(PoseTrackerConfig, pose_cfg)
        self.hand_tracker: Optional[HandTracker] = None      # created on demand
        self.pose_tracker: Optional[PoseTracker] = None

        engine_cfg = build(EngineConfig, section(config, "engine"))
        self.hand_feature_config = build(HandFeatureConfig, section(config, "hand"))
        detectors = build_default_detectors()
        detectors.extend(build_custom_detectors(config.get("custom_gestures")))
        hand_recognizer = HandGestureRecognizer(
            detectors=detectors,
            feature_config=self.hand_feature_config,
            # Detect a little below the engine threshold; the engine smooths
            # confidence over time and makes the final call.
            min_confidence=engine_cfg.min_confidence * 0.8,
        )
        pose_recognizer = PoseGestureRecognizer(
            feature_config=build(PoseFeatureConfig, section(config, "pose")),
            min_confidence=engine_cfg.min_confidence * 0.8,
            swap_sides=self.mirror_sides,
        )
        mappings = config.get("gestures") or {}
        self.engine = GestureEngine(
            hand_recognizer=hand_recognizer,
            pose_recognizer=pose_recognizer,
            config=engine_cfg,
            overrides=mappings,
        )

        self.actions = ActionManager(
            mappings=mappings,
            keyboard=KeyboardController(dry_run=dry_run),
            mouse=MouseController(dry_run=dry_run),
            enabled=bool(app_cfg.get("start_enabled", True)),
            dry_run=dry_run,
        )
        self.actions.mode_callback = lambda name: self.set_mode(Mode.parse(name))
        self.actions.enable_callback = self.set_enabled

        self.mouse_config = build(MouseConfig, section(config, "mouse"))
        self.virtual_mouse = VirtualMouse(self.actions.mouse, self.mouse_config)

        overlay_cfg = build(OverlayConfig, section(config, "overlay"))
        self.hotkeys = {str(k): str(v) for k, v in section(config, "hotkeys").items()}
        self.overlay = Overlay(overlay_cfg, hotkeys=self.hotkeys)
        self.overlay_enabled = overlay_cfg.enabled

        self.mode = Mode.parse(app_cfg.get("start_mode", "HAND_CONTROL"))
        self.profile = str(app_cfg.get("active_profile", "default"))
        self.fps = FPSCounter()
        self._message = ""
        self._message_until = 0.0
        self._listener = None
        self._cached_hands: List[Any] = []
        self._cached_pose = None
        self._apply_mode_suppression()

    # -- lazy tracker construction ----------------------------------------
    def _ensure_hand_tracker(self) -> HandTracker:
        if self.hand_tracker is None:
            logger.info("Loading MediaPipe Hands model")
            self.hand_tracker = HandTracker(
                self._hand_tracker_config, swap_handedness=self.mirror_handedness
            ).open()
        return self.hand_tracker

    def _ensure_pose_tracker(self) -> PoseTracker:
        if self.pose_tracker is None:
            logger.info("Loading MediaPipe Pose model")
            self.pose_tracker = PoseTracker(self._pose_tracker_config).open()
        return self.pose_tracker

    # -- state -------------------------------------------------------------
    def notify(self, text: str, seconds: float = 1.6) -> None:
        self._message = text
        self._message_until = time.perf_counter() + seconds
        logger.info(text)

    def _apply_mode_suppression(self) -> None:
        """In MOUSE_CONTROL the virtual mouse owns pinch, so the engine drops it."""
        if self.mode is Mode.MOUSE_CONTROL and self.mouse_config.pinch_click:
            self.engine.suppress(self.mouse_config.suppress_gestures or [])
        else:
            self.engine.suppress([])

    def set_mode(self, mode: Mode) -> None:
        if mode is self.mode:
            return
        # Release whatever the previous mode was holding before switching.
        self.actions.handle_events(self.engine.reset())
        self.actions.release_all()
        self.virtual_mouse.reset()
        self.mode = mode
        self._cached_hands = []
        self._cached_pose = None
        self._apply_mode_suppression()
        self.notify(f"Mode: {mode.value}")

    def set_enabled(self, value: Optional[bool] = None) -> None:
        target = (not self.actions.enabled) if value is None else bool(value)
        if target == self.actions.enabled:
            return
        if not target:
            self.actions.handle_events(self.engine.reset())
            self.virtual_mouse.reset()
        self.actions.set_enabled(target)
        self.notify("Input ARMED" if target else "Input DISABLED")

    def panic(self) -> None:
        """Emergency stop: release everything, stop generating input."""
        self.actions.handle_events(self.engine.reset())
        self.virtual_mouse.reset()
        self.actions.set_enabled(False)
        self.actions.release_all()
        if self.mode is not Mode.DISABLED:
            self.set_mode(Mode.DISABLED)
        self.notify("EMERGENCY STOP - input disabled", seconds=3.0)

    def stop(self) -> None:
        self.running = False

    # -- global hotkeys (used when the overlay window is not shown) --------
    def _start_global_listener(self) -> None:
        try:
            from pynput import keyboard as pynput_keyboard
        except Exception:  # pragma: no cover
            logger.warning("pynput keyboard listener unavailable")
            return

        def on_press(key):
            if key == pynput_keyboard.Key.esc:
                self.panic()
            elif key == pynput_keyboard.Key.f9:
                self.stop()

        try:
            self._listener = pynput_keyboard.Listener(on_press=on_press)
            self._listener.daemon = True
            self._listener.start()
            logger.info("Global hotkeys active: ESC = emergency stop, F9 = quit")
        except Exception:  # pragma: no cover - needs OS accessibility permission
            logger.warning(
                "Could not start the global hotkey listener (grant accessibility "
                "permission to your terminal). Use Ctrl+C to stop.",
                exc_info=True,
            )

    def _stop_global_listener(self) -> None:
        if self._listener is not None:
            try:
                self._listener.stop()
            except Exception:  # pragma: no cover
                pass
            self._listener = None

    # -- keyboard handling for the overlay window --------------------------
    def _handle_key(self, code: int) -> None:
        if code in (-1, 255):
            return
        keys = self.hotkeys
        if code == _key_code(keys.get("quit", "q")):
            self.stop()
        elif code == _key_code(keys.get("panic", "esc")):
            self.panic()
        elif code == _key_code(keys.get("toggle_enabled", "e")):
            self.set_enabled(None)
        elif code == _key_code(keys.get("toggle_overlay", "o")):
            self.overlay_enabled = not self.overlay_enabled
            if not self.overlay_enabled:
                self.overlay.close()
                self._start_global_listener()
            self.notify(f"Overlay {'on' if self.overlay_enabled else 'off'}")
        elif code == _key_code(keys.get("toggle_help", "h")):
            self.overlay.toggle_help()
        elif code == _key_code(keys.get("mode_disabled", "0")):
            self.set_mode(Mode.DISABLED)
        elif code == _key_code(keys.get("mode_hand", "1")):
            self.set_mode(Mode.HAND_CONTROL)
        elif code == _key_code(keys.get("mode_body", "2")):
            self.set_mode(Mode.BODY_CONTROL)
        elif code == _key_code(keys.get("mode_mouse", "3")):
            self.set_mode(Mode.MOUSE_CONTROL)

    # -- helpers -----------------------------------------------------------
    def _select_control_hand(self, features: Sequence[Any]):
        """Pick the hand that drives the cursor, per ``mouse.hand``."""
        if not features:
            return None
        wanted = (self.mouse_config.hand or "any").lower()
        if wanted in ("left", "right"):
            for item in features:
                if item.handedness == wanted:
                    return item
            return None
        return features[0]

    # -- main loop ---------------------------------------------------------
    def run(self) -> int:
        self.camera.open()
        width, height = self.camera.resolution
        logger.info("Camera %dx%d opened", width, height)
        if self.dry_run:
            logger.warning("DRY RUN: gestures are recognised but no input is generated")

        global_listener_cfg = self.hotkeys.get("global_listener", "auto")
        if resolve_tristate(global_listener_cfg, not self.overlay_enabled):
            self._start_global_listener()

        self.running = True
        frame_index = 0
        failures = 0
        try:
            while self.running:
                ok, frame = self.camera.read()
                if not ok or frame is None:
                    failures += 1
                    if failures > 30:
                        raise CameraError("Camera stopped delivering frames")
                    continue
                failures = 0
                frame_index += 1
                now = time.perf_counter()
                self.fps.tick(now)

                needs_hands = self.mode in (Mode.HAND_CONTROL, Mode.MOUSE_CONTROL)
                needs_pose = self.mode is Mode.BODY_CONTROL
                run_inference = (frame_index % self.detect_every_n) == 0

                if (needs_hands or needs_pose) and run_inference:
                    # One conversion per frame, shared by both trackers.
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    rgb.flags.writeable = False
                    self._cached_hands = (
                        self._ensure_hand_tracker().process(rgb, now=now)
                        if needs_hands else []
                    )
                    self._cached_pose = (
                        self._ensure_pose_tracker().process(rgb, now=now)
                        if needs_pose else None
                    )
                elif not (needs_hands or needs_pose):
                    self._cached_hands = []
                    self._cached_pose = None

                hands = self._cached_hands
                pose = self._cached_pose

                features = [
                    extract_features(observation, self.hand_feature_config)
                    for observation in hands
                ]

                if self.mode is not Mode.DISABLED:
                    events = self.engine.update(
                        hand_features=features if needs_hands else None,
                        pose=pose if needs_pose else None,
                        now=now,
                    )
                    self.actions.handle_events(events)

                if self.mode is Mode.MOUSE_CONTROL:
                    self.virtual_mouse.update(
                        self._select_control_hand(features),
                        enabled=self.actions.enabled,
                        now=now,
                    )
                elif self.virtual_mouse.status != "idle":
                    self.virtual_mouse.reset()

                if self.overlay_enabled:
                    gesture, confidence = self.engine.primary_gesture
                    state = OverlayState(
                        mode=self.mode.value,
                        enabled=self.actions.enabled,
                        gesture=gesture,
                        confidence=confidence,
                        action=self.actions.last_action,
                        fps=self.fps.fps,
                        resolution=self.camera.resolution,
                        hands=hands,
                        pose=pose,
                        active_gestures=dict(self.engine.active_gestures),
                        mouse_status=(
                            self.virtual_mouse.status
                            if self.mode is Mode.MOUSE_CONTROL
                            else ""
                        ),
                        mouse_region=self.mouse_config.region,
                        message=self._message if now < self._message_until else "",
                        profile=self.profile,
                    )
                    self.overlay.render(frame, state)
                    self._handle_key(self.overlay.show(frame))
                else:
                    time.sleep(0.001)  # be polite to the CPU when headless
        except KeyboardInterrupt:
            logger.info("Interrupted")
        finally:
            self.shutdown()
        return 0

    def shutdown(self) -> None:
        logger.info("Shutting down")
        try:
            self.actions.handle_events(self.engine.reset())
        except Exception:  # pragma: no cover
            logger.exception("Failed to flush gesture events")
        self.actions.release_all()
        self.virtual_mouse.reset()
        self._stop_global_listener()
        if self.hand_tracker is not None:
            self.hand_tracker.close()
        if self.pose_tracker is not None:
            self.pose_tracker.close()
        self.camera.close()
        self.overlay.close()


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="visioncontrol",
        description="Webcam hand and body gestures as keyboard/mouse input.",
    )
    parser.add_argument("--config", default=None, help="path to gestures.yaml")
    parser.add_argument("--profile", default=None, help="config profile to activate")
    parser.add_argument("--mode", default=None, help="start mode (%s)" % "|".join(m.value for m in Mode))
    parser.add_argument("--camera", type=int, default=None, help="camera index")
    parser.add_argument("--width", type=int, default=None, help="capture width")
    parser.add_argument("--height", type=int, default=None, help="capture height")
    parser.add_argument("--no-overlay", action="store_true", help="run without the debug window")
    parser.add_argument("--no-flip", action="store_true", help="disable the mirrored view")
    parser.add_argument(
        "--dry-run", action="store_true", help="recognise gestures without generating input"
    )
    parser.add_argument(
        "--disarmed", action="store_true", help="start with input generation off"
    )
    parser.add_argument("--log-level", default="INFO", help="DEBUG, INFO, WARNING, ERROR")
    parser.add_argument(
        "--list-actions", action="store_true", help="print available action types and exit"
    )
    return parser.parse_args(argv)


def apply_cli_overrides(config: Dict[str, Any], args: argparse.Namespace) -> None:
    camera = config.setdefault("camera", {})
    if args.camera is not None:
        camera["index"] = args.camera
    if args.width is not None:
        camera["width"] = args.width
    if args.height is not None:
        camera["height"] = args.height
    if args.no_flip:
        camera["flip_horizontal"] = False
    if args.no_overlay:
        config.setdefault("overlay", {})["enabled"] = False
    if args.mode:
        config.setdefault("app", {})["start_mode"] = Mode.parse(args.mode).value
    if args.disarmed:
        config.setdefault("app", {})["start_enabled"] = False


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.list_actions:
        print("Available actions:")
        for name in ActionManager.available_actions():
            print(f"  {name}")
        return 0

    try:
        config = load_config(args.config, profile=args.profile)
    except Exception as exc:
        logger.error("Configuration error: %s", exc)
        return 2
    apply_cli_overrides(config, args)

    app = VisionControlApp(config, dry_run=args.dry_run)

    def _on_signal(_signum, _frame):
        app.stop()

    signal.signal(signal.SIGINT, _on_signal)
    try:
        signal.signal(signal.SIGTERM, _on_signal)
    except (AttributeError, ValueError):  # pragma: no cover - platform dependent
        pass

    try:
        return app.run()
    except CameraError as exc:
        logger.error("%s", exc)
        return 3
    except ModelError as exc:
        logger.error("%s", exc)
        return 4
    except Exception as exc:  # pragma: no cover - top level guard
        logger.exception("Fatal error: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())

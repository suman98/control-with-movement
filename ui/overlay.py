"""Debug overlay: landmarks + heads-up display, drawn with OpenCV.

The overlay is presentation only. It never decides anything; it renders an
:class:`OverlayState` that the application fills in each frame. Disabling it
(``overlay.enabled: false`` or ``--no-overlay``) removes all drawing work.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from vision.hand_tracker import HAND_CONNECTIONS
from vision.pose_tracker import POSE_CONNECTIONS

def draw_landmarks(
    frame: np.ndarray,
    landmarks: np.ndarray,
    connections: Sequence[Tuple[int, int]],
    point_color: Tuple[int, int, int] = (90, 220, 120),
    line_color: Tuple[int, int, int] = (200, 200, 200),
    radius: int = 3,
    min_visibility: float = 0.0,
) -> None:
    """Draw a landmark skeleton from a normalised (N, 3+) array, in place."""
    if landmarks is None or len(landmarks) == 0:
        return
    h, w = frame.shape[:2]
    pixels = [
        (int(round(float(lm[0]) * w)), int(round(float(lm[1]) * h))) for lm in landmarks
    ]
    visible = [
        (landmarks.shape[1] < 4 or float(lm[3]) >= min_visibility) for lm in landmarks
    ]
    for start, end in connections:
        if start >= len(pixels) or end >= len(pixels):
            continue
        if visible[start] and visible[end]:
            cv2.line(frame, pixels[start], pixels[end], line_color, 1, cv2.LINE_AA)
    for point, is_visible in zip(pixels, visible):
        if is_visible:
            cv2.circle(frame, point, radius, point_color, -1, cv2.LINE_AA)


WHITE = (255, 255, 255)
GREY = (170, 170, 170)
GREEN = (90, 220, 120)
AMBER = (60, 190, 255)
RED = (70, 70, 240)
CYAN = (230, 200, 70)
BLACK = (0, 0, 0)

FONT = cv2.FONT_HERSHEY_SIMPLEX


@dataclass
class OverlayConfig:
    enabled: bool = True
    window_name: str = "VisionControl"
    draw_hands: bool = True
    draw_pose: bool = True
    show_help: bool = True
    panel_alpha: float = 0.55
    font_scale: float = 0.6


@dataclass
class OverlayState:
    """Everything the HUD shows for the current frame."""

    mode: str = "DISABLED"
    enabled: bool = True
    gesture: Optional[str] = None
    confidence: float = 0.0
    action: str = "-"
    fps: float = 0.0
    resolution: Tuple[int, int] = (0, 0)
    hands: Sequence[Any] = field(default_factory=tuple)     # HandObservation
    pose: Any = None                                        # PoseObservation
    active_gestures: Dict[str, float] = field(default_factory=dict)
    mouse_status: str = ""
    mouse_region: Optional[Dict[str, float]] = None
    message: str = ""
    profile: str = "default"


class Overlay:
    """Draws landmarks and the HUD onto the BGR frame, in place."""

    def __init__(
        self,
        config: Optional[OverlayConfig] = None,
        hotkeys: Optional[Dict[str, str]] = None,
    ) -> None:
        self.config = config or OverlayConfig()
        self.hotkeys = hotkeys or {}
        self.show_help = self.config.show_help
        self._window_open = False

    # -- window ------------------------------------------------------------
    def ensure_window(self) -> None:
        if not self._window_open:
            cv2.namedWindow(self.config.window_name, cv2.WINDOW_NORMAL)
            self._window_open = True

    def show(self, frame: np.ndarray) -> int:
        """Display the frame and return the pressed key code (-1 if none)."""
        self.ensure_window()
        cv2.imshow(self.config.window_name, frame)
        return cv2.waitKey(1) & 0xFF

    def close(self) -> None:
        if self._window_open:
            cv2.destroyWindow(self.config.window_name)
            self._window_open = False
        cv2.destroyAllWindows()

    def toggle_help(self) -> None:
        self.show_help = not self.show_help

    # -- drawing -----------------------------------------------------------
    def render(self, frame: np.ndarray, state: OverlayState) -> np.ndarray:
        if self.config.draw_hands and state.hands:
            for observation in state.hands:
                self._draw_landmarks(
                    frame, observation.landmarks, HAND_CONNECTIONS,
                    point_color=(120, 220, 120), radius=3,
                )
        if self.config.draw_pose and state.pose is not None:
            self._draw_landmarks(
                frame, state.pose.landmarks, POSE_CONNECTIONS,
                point_color=(80, 200, 255), radius=4, min_visibility=0.4,
            )
        if state.mouse_region and state.mode == "MOUSE_CONTROL":
            self._draw_region(frame, state.mouse_region)
        self._draw_hud(frame, state)
        if self.show_help:
            self._draw_help(frame)
        return frame

    def _draw_landmarks(self, frame: np.ndarray, landmarks: np.ndarray,
                        connections: Sequence[Tuple[int, int]], **kwargs) -> None:
        draw_landmarks(frame, landmarks, connections, **kwargs)

    def _draw_region(self, frame: np.ndarray, region: Dict[str, float]) -> None:
        h, w = frame.shape[:2]
        x1 = int(float(region.get("x_min", 0.0)) * w)
        x2 = int(float(region.get("x_max", 1.0)) * w)
        y1 = int(float(region.get("y_min", 0.0)) * h)
        y2 = int(float(region.get("y_max", 1.0)) * h)
        cv2.rectangle(frame, (x1, y1), (x2, y2), CYAN, 1)
        cv2.putText(frame, "mouse area", (x1 + 6, y1 + 18), FONT, 0.45, CYAN, 1, cv2.LINE_AA)

    def _panel(self, frame: np.ndarray, x: int, y: int, w: int, h: int) -> None:
        """Darken a rectangle so text stays readable over any background."""
        h_frame, w_frame = frame.shape[:2]
        x2 = min(x + w, w_frame)
        y2 = min(y + h, h_frame)
        x = max(x, 0)
        y = max(y, 0)
        if x2 <= x or y2 <= y:
            return
        roi = frame[y:y2, x:x2]
        overlay = np.zeros_like(roi)
        alpha = float(self.config.panel_alpha)
        cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0, dst=roi)

    def _draw_hud(self, frame: np.ndarray, state: OverlayState) -> None:
        scale = float(self.config.font_scale)
        line_h = int(26 * max(scale / 0.6, 0.8))
        rows = [
            ("Gesture", (state.gesture or "-").upper(),
             GREEN if state.gesture else GREY),
            ("Action", state.action or "-", AMBER),
            ("Confidence", f"{state.confidence:.2f}", WHITE),
            ("FPS", f"{state.fps:.0f}", WHITE),
            ("Mode", state.mode.replace("_", " "), CYAN),
            ("Camera", f"{state.resolution[0]}x{state.resolution[1]}", GREY),
        ]
        if state.mouse_status:
            rows.append(("Mouse", state.mouse_status, WHITE))
        if state.profile and state.profile != "default":
            rows.append(("Profile", state.profile, GREY))

        width = 320
        height = 52 + line_h * len(rows) + 12
        self._panel(frame, 10, 10, width, height)

        cv2.putText(frame, "VISION CONTROL", (24, 42), FONT, scale * 1.15, WHITE, 2, cv2.LINE_AA)
        status_text = "ARMED" if state.enabled else "DISABLED"
        status_color = GREEN if state.enabled else RED
        cv2.putText(
            frame, status_text, (24 + 210, 42), FONT, scale * 0.85, status_color, 2, cv2.LINE_AA
        )

        y = 42 + line_h
        for name, value, color in rows:
            cv2.putText(frame, f"{name}:", (24, y), FONT, scale, GREY, 1, cv2.LINE_AA)
            cv2.putText(frame, str(value), (24 + 130, y), FONT, scale, color, 1, cv2.LINE_AA)
            y += line_h

        if len(state.active_gestures) > 1:
            extra = ", ".join(
                f"{n}({c:.2f})" for n, c in sorted(
                    state.active_gestures.items(), key=lambda kv: -kv[1]
                )[:4]
            )
            cv2.putText(frame, extra, (24, y - 4), FONT, scale * 0.7, GREY, 1, cv2.LINE_AA)

        if state.message:
            h_frame = frame.shape[0]
            cv2.putText(
                frame, state.message, (24, h_frame - 18), FONT, scale * 0.8, AMBER, 1, cv2.LINE_AA
            )

    def _draw_help(self, frame: np.ndarray) -> None:
        keys = self.hotkeys
        lines = [
            f"[{keys.get('mode_disabled', '0')}] disabled   "
            f"[{keys.get('mode_hand', '1')}] hand   "
            f"[{keys.get('mode_body', '2')}] body   "
            f"[{keys.get('mode_mouse', '3')}] mouse",
            f"[{keys.get('toggle_enabled', 'e')}] arm/disarm   "
            f"[{keys.get('toggle_overlay', 'o')}] overlay   "
            f"[{keys.get('toggle_help', 'h')}] help",
            f"[{keys.get('panic', 'esc')}] EMERGENCY STOP   "
            f"[{keys.get('quit', 'q')}] quit",
        ]
        h, w = frame.shape[:2]
        panel_h = 22 * len(lines) + 16
        self._panel(frame, 10, h - panel_h - 10, 460, panel_h)
        y = h - panel_h + 12
        for line in lines:
            cv2.putText(frame, line, (22, y), FONT, 0.45, WHITE, 1, cv2.LINE_AA)
            y += 22

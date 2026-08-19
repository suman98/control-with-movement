"""Mouse output and the virtual (finger-driven) mouse.

Two classes:

* :class:`MouseController` - clicks, drags, scrolling, absolute/relative moves.
* :class:`VirtualMouse` - maps an index fingertip in camera space to a screen
  position, with an active region, sensitivity, dead zone, smoothing, screen
  clamping, pinch-to-click and pinch-and-hold-to-drag.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple, Union

from pynput.mouse import Button, Controller

logger = logging.getLogger(__name__)

_BUTTONS = {"left": Button.left, "right": Button.right, "middle": Button.middle}


def parse_button(name: Union[str, Button, None]) -> Button:
    if isinstance(name, Button):
        return name
    key = (name or "left").strip().lower()
    if key not in _BUTTONS:
        raise ValueError(f"Unknown mouse button {name!r}; use left, right or middle")
    return _BUTTONS[key]


def detect_screen_size() -> Optional[Tuple[int, int]]:
    """Best-effort screen size without adding a dependency (tkinter is stdlib)."""
    try:
        import tkinter as tk

        root = tk.Tk()
        root.withdraw()
        size = (root.winfo_screenwidth(), root.winfo_screenheight())
        root.destroy()
        return size
    except Exception:  # pragma: no cover - headless / no tkinter
        logger.debug("Screen size autodetection failed", exc_info=True)
        return None


class MouseController:
    """Wrapper around ``pynput.mouse.Controller`` with held-button tracking."""

    def __init__(self, dry_run: bool = False) -> None:
        self.dry_run = dry_run
        self._controller = Controller() if not dry_run else None
        self._held: Set[Button] = set()
        self._virtual_position: Tuple[float, float] = (0.0, 0.0)

    @property
    def position(self) -> Tuple[float, float]:
        if self._controller is not None:
            x, y = self._controller.position
            return float(x), float(y)
        return self._virtual_position

    def move_to(self, x: float, y: float) -> None:
        self._virtual_position = (float(x), float(y))
        if self._controller is not None:
            self._controller.position = (int(round(x)), int(round(y)))

    def move_by(self, dx: float, dy: float) -> None:
        if self._controller is not None:
            self._controller.move(int(round(dx)), int(round(dy)))
        else:
            x, y = self._virtual_position
            self._virtual_position = (x + dx, y + dy)

    def click(self, button: Union[str, Button] = "left", count: int = 1) -> None:
        resolved = parse_button(button)
        logger.debug("mouse click %s x%d", resolved, count)
        if self._controller is not None:
            self._controller.click(resolved, max(1, int(count)))

    def press(self, button: Union[str, Button] = "left") -> None:
        resolved = parse_button(button)
        if resolved in self._held:
            return
        self._held.add(resolved)
        logger.debug("mouse press %s", resolved)
        if self._controller is not None:
            self._controller.press(resolved)

    def release(self, button: Union[str, Button] = "left") -> None:
        resolved = parse_button(button)
        self._held.discard(resolved)
        logger.debug("mouse release %s", resolved)
        if self._controller is not None:
            self._controller.release(resolved)

    def scroll(self, dx: float = 0.0, dy: float = 0.0) -> None:
        if self._controller is not None:
            self._controller.scroll(int(round(dx)), int(round(dy)))

    @property
    def held_buttons(self) -> Tuple[Button, ...]:
        return tuple(self._held)

    def release_all(self) -> None:
        for button in tuple(self._held):
            try:
                if self._controller is not None:
                    self._controller.release(button)
            except Exception:  # pragma: no cover
                logger.exception("Failed to release %s", button)
        self._held.clear()


@dataclass
class MouseConfig:
    enabled: bool = True
    hand: str = "any"                 # right | left | any
    screen_width: Optional[int] = None
    screen_height: Optional[int] = None
    region: Dict[str, float] = field(
        default_factory=lambda: {"x_min": 0.2, "x_max": 0.8, "y_min": 0.2, "y_max": 0.8}
    )
    sensitivity: float = 1.0
    smoothing: float = 0.35
    deadzone: float = 3.0
    max_step: float = 220.0
    edge_margin: int = 1
    pinch_click: bool = True
    drag_delay: float = 0.35
    click_cooldown: float = 0.30
    # Gestures the virtual mouse owns in MOUSE_CONTROL mode; the gesture engine
    # ignores them so a pinch does not both click and fire a mapped action.
    suppress_gestures: List[str] = field(default_factory=lambda: ["pinch"])


class VirtualMouse:
    """Index-fingertip cursor control with pinch click/drag.

    Coordinate pipeline::

        fingertip (0..1 camera space)
          -> active region crop            (region)
          -> centre-relative gain          (sensitivity)
          -> screen pixels                 (screen size)
          -> dead zone + EMA smoothing     (deadzone, smoothing)
          -> per-frame step clamp + bounds (max_step, edge_margin)
    """

    def __init__(
        self,
        mouse: MouseController,
        config: Optional[MouseConfig] = None,
        screen_size: Optional[Tuple[int, int]] = None,
    ) -> None:
        self.mouse = mouse
        self.config = config or MouseConfig()
        width = self.config.screen_width
        height = self.config.screen_height
        if not width or not height:
            detected = screen_size or detect_screen_size() or (1920, 1080)
            width, height = detected
            if screen_size is None and (self.config.screen_width or self.config.screen_height):
                logger.warning("Incomplete screen size in config; using %sx%s", width, height)
        self.screen_size: Tuple[int, int] = (int(width), int(height))

        self._position: Optional[Tuple[float, float]] = None
        self._pinched = False
        self._pinch_started = 0.0
        self._dragging = False
        self._last_click = 0.0
        self.status: str = "idle"

    # -- helpers -----------------------------------------------------------
    def reset(self) -> None:
        """Drop cursor state and release a drag (mode switch / panic)."""
        if self._dragging:
            self.mouse.release("left")
        self._position = None
        self._pinched = False
        self._dragging = False
        self.status = "idle"

    def _map_to_screen(self, nx: float, ny: float) -> Tuple[float, float]:
        cfg = self.config
        region = cfg.region or {}
        x_min = float(region.get("x_min", 0.0))
        x_max = float(region.get("x_max", 1.0))
        y_min = float(region.get("y_min", 0.0))
        y_max = float(region.get("y_max", 1.0))
        span_x = max(x_max - x_min, 1e-6)
        span_y = max(y_max - y_min, 1e-6)

        rel_x = (nx - x_min) / span_x
        rel_y = (ny - y_min) / span_y
        # Sensitivity expands (or shrinks) motion about the region centre.
        rel_x = 0.5 + (rel_x - 0.5) * float(cfg.sensitivity)
        rel_y = 0.5 + (rel_y - 0.5) * float(cfg.sensitivity)

        width, height = self.screen_size
        margin = int(cfg.edge_margin)
        x = min(max(rel_x * width, margin), width - 1 - margin)
        y = min(max(rel_y * height, margin), height - 1 - margin)
        return x, y

    # -- per-frame update --------------------------------------------------
    def update(
        self,
        features,
        enabled: bool = True,
        now: Optional[float] = None,
    ) -> Optional[Tuple[float, float]]:
        """Move the cursor from ``features`` (a :class:`HandFeatures`).

        Returns the new cursor position, or ``None`` when nothing moved.
        """
        now = time.perf_counter() if now is None else now
        if features is None or not enabled or not self.config.enabled:
            if self._dragging:
                self.mouse.release("left")
                self._dragging = False
            self.status = "no hand" if features is None else "off"
            return None

        target = self._map_to_screen(float(features.index_tip[0]), float(features.index_tip[1]))

        if self._position is None:
            self._position = target
        else:
            px, py = self._position
            dx, dy = target[0] - px, target[1] - py
            distance = (dx * dx + dy * dy) ** 0.5
            if distance <= self.config.deadzone:
                dx = dy = 0.0                       # dead zone kills jitter
            else:
                smoothing = min(max(float(self.config.smoothing), 0.01), 1.0)
                dx *= smoothing
                dy *= smoothing
                step = (dx * dx + dy * dy) ** 0.5
                max_step = float(self.config.max_step)
                if max_step > 0 and step > max_step:  # anti-teleport on tracking jumps
                    scale = max_step / step
                    dx *= scale
                    dy *= scale
            self._position = (px + dx, py + dy)

        self.mouse.move_to(*self._position)
        self.status = "tracking"

        if self.config.pinch_click:
            self._update_pinch(features, now)
        return self._position

    def _update_pinch(self, features, now: float) -> None:
        cfg = features.config
        # Hysteresis: close to pinch, further apart to release.
        if self._pinched:
            pinched = features.pinch_ratio < cfg.pinch_open
        else:
            pinched = features.pinch_ratio < cfg.pinch_close

        if pinched and not self._pinched:
            self._pinched = True
            self._pinch_started = now
        elif pinched and self._pinched:
            if not self._dragging and (now - self._pinch_started) >= self.config.drag_delay:
                self._dragging = True
                self.mouse.press("left")
                self.status = "drag"
        elif not pinched and self._pinched:
            self._pinched = False
            if self._dragging:
                self._dragging = False
                self.mouse.release("left")
                self.status = "tracking"
            elif (now - self._last_click) >= self.config.click_cooldown:
                self._last_click = now
                self.mouse.click("left")
                self.status = "click"

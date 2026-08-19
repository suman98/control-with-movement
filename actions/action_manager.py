"""Action layer: gesture events -> keyboard / mouse input.

The mapping lives in YAML, so a new binding is a config edit. A new *kind* of
action is a single registered handler::

    @ActionManager.register("volume_up")
    def _volume_up(manager, event, spec):
        manager.keyboard.tap("media_volume_up")
        return "VOLUME UP"

Handlers receive the manager (for controllers and callbacks), the
:class:`GestureEvent` (which carries the START/HOLD/REPEAT/END phase) and the
spec dict from the config.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Dict, List, Mapping, Optional

from actions.keyboard import KeyboardController
from actions.mouse import MouseController
from gestures.gesture_engine import GestureEvent, GesturePhase

logger = logging.getLogger(__name__)

Handler = Callable[["ActionManager", GestureEvent, Mapping[str, Any]], Optional[str]]


class ActionError(RuntimeError):
    pass


class ActionManager:
    """Executes the action bound to a gesture, honouring the emergency stop."""

    _HANDLERS: Dict[str, Handler] = {}

    # -- registry ----------------------------------------------------------
    @classmethod
    def register(cls, name: str) -> Callable[[Handler], Handler]:
        """Decorator that registers a new action type."""

        def decorator(func: Handler) -> Handler:
            cls._HANDLERS[name.lower()] = func
            return func

        return decorator

    @classmethod
    def available_actions(cls) -> List[str]:
        return sorted(cls._HANDLERS)

    # -- construction ------------------------------------------------------
    def __init__(
        self,
        mappings: Optional[Mapping[str, Mapping[str, Any]]] = None,
        keyboard: Optional[KeyboardController] = None,
        mouse: Optional[MouseController] = None,
        enabled: bool = True,
        dry_run: bool = False,
    ) -> None:
        self.keyboard = keyboard or KeyboardController(dry_run=dry_run)
        self.mouse = mouse or MouseController(dry_run=dry_run)
        self.mappings: Dict[str, Dict[str, Any]] = {}
        self.set_mappings(mappings or {})
        self._enabled = bool(enabled)

        # Wired by the application; keeps the action layer decoupled from it.
        self.mode_callback: Optional[Callable[[str], None]] = None
        self.enable_callback: Optional[Callable[[Optional[bool]], None]] = None

        self.last_action: str = "-"
        self.last_action_time: float = 0.0
        self._interval_marks: Dict[str, float] = {}

    def set_mappings(self, mappings: Mapping[str, Mapping[str, Any]]) -> None:
        self.mappings = {
            str(name).lower(): dict(spec or {}) for name, spec in (mappings or {}).items()
        }
        self.validate()

    def validate(self) -> List[str]:
        """Warn about unknown action types instead of failing at gesture time."""
        problems: List[str] = []
        for gesture, spec in self.mappings.items():
            action = str(spec.get("action", "none")).lower()
            if action not in self._HANDLERS:
                problems.append(
                    f"gesture {gesture!r}: unknown action {action!r} "
                    f"(known: {', '.join(self.available_actions())})"
                )
        for problem in problems:
            logger.warning(problem)
        return problems

    # -- enable / disable --------------------------------------------------
    @property
    def enabled(self) -> bool:
        return self._enabled

    def set_enabled(self, value: bool) -> None:
        value = bool(value)
        if value == self._enabled:
            return
        self._enabled = value
        if not value:
            self.release_all()
        logger.info("Input generation %s", "ENABLED" if value else "DISABLED")

    def release_all(self) -> None:
        """Emergency stop: drop every held key and mouse button."""
        self.keyboard.release_all()
        self.mouse.release_all()
        self._interval_marks.clear()

    # -- execution ---------------------------------------------------------
    def spec_for(self, gesture: str) -> Optional[Dict[str, Any]]:
        return self.mappings.get(str(gesture).lower())

    def handle_events(self, events: List[GestureEvent]) -> List[str]:
        """Execute every mapped event. Returns human-readable action labels."""
        performed: List[str] = []
        for event in events:
            label = self.handle(event)
            if label:
                performed.append(label)
        return performed

    def handle(self, event: GestureEvent) -> Optional[str]:
        spec = self.spec_for(event.gesture)
        if not spec:
            return None
        action = str(spec.get("action", "none")).lower()
        handler = self._HANDLERS.get(action)
        if handler is None:
            return None

        # Control actions (mode switch, panic) must work even while disabled -
        # otherwise there would be no gesture way back from a disabled state.
        control = action in {"mode", "toggle", "disable", "enable", "none"}
        # While disabled only control actions and *releases* run: a key that is
        # already held must still be released, never left stuck down.
        if not self._enabled and not control and event.phase is not GesturePhase.END:
            return None

        try:
            label = handler(self, event, spec)
        except Exception:  # pragma: no cover - defensive, keeps the loop alive
            logger.exception("Action %r failed for gesture %r", action, event.gesture)
            return None

        if label:
            self.last_action = label
            self.last_action_time = event.timestamp
        return label

    # -- helpers used by handlers -----------------------------------------
    def _interval_ready(self, event: GestureEvent, spec: Mapping[str, Any]) -> bool:
        """Rate-limit repeat-while-held actions such as scrolling."""
        interval = float(spec.get("interval", 0.12) or 0.0)
        if interval <= 0.0:
            return True
        key = f"{event.gesture}:{spec.get('action')}"
        last = self._interval_marks.get(key, 0.0)
        if (event.timestamp - last) < interval:
            return False
        self._interval_marks[key] = event.timestamp
        return True


def _key_of(spec: Mapping[str, Any]) -> Any:
    key = spec.get("key", spec.get("keys"))
    if key is None:
        raise ActionError(f"Action {spec.get('action')!r} requires 'key' or 'keys'")
    return key


def _label(spec: Mapping[str, Any], fallback: str) -> str:
    value = spec.get("label")
    if value:
        return str(value)
    return fallback


# ---------------------------------------------------------------------------
# built-in handlers
# ---------------------------------------------------------------------------

@ActionManager.register("key_press")
def _key_press(manager: ActionManager, event: GestureEvent, spec: Mapping[str, Any]):
    """Tap once on start, and again on every auto-repeat tick."""
    if event.phase not in (GesturePhase.START, GesturePhase.REPEAT):
        return None
    key = _key_of(spec)
    if isinstance(key, (list, tuple)):
        manager.keyboard.hotkey(key)
    else:
        manager.keyboard.tap(key)
    return _label(spec, str(key).upper())


@ActionManager.register("key_hold")
def _key_hold(manager: ActionManager, event: GestureEvent, spec: Mapping[str, Any]):
    """Press while the gesture is held, release when it ends."""
    key = _key_of(spec)
    if event.phase is GesturePhase.START:
        manager.keyboard.press(key)
        return _label(spec, f"{str(key).upper()} (hold)")
    if event.phase is GesturePhase.END:
        manager.keyboard.release(key)
        return _label(spec, f"{str(key).upper()} (release)")
    return None


@ActionManager.register("key_release")
def _key_release(manager: ActionManager, event: GestureEvent, spec: Mapping[str, Any]):
    if event.phase is not GesturePhase.START:
        return None
    key = _key_of(spec)
    manager.keyboard.release(key)
    return _label(spec, f"{str(key).upper()} (release)")


@ActionManager.register("hotkey")
def _hotkey(manager: ActionManager, event: GestureEvent, spec: Mapping[str, Any]):
    if event.phase not in (GesturePhase.START, GesturePhase.REPEAT):
        return None
    keys = _key_of(spec)
    manager.keyboard.hotkey(keys)
    text = "+".join(str(k) for k in keys) if isinstance(keys, (list, tuple)) else str(keys)
    return _label(spec, text.upper())


@ActionManager.register("sequence")
def _sequence(manager: ActionManager, event: GestureEvent, spec: Mapping[str, Any]):
    """Tap several keys one after another, e.g. a diagonal game input.

    Unlike ``hotkey`` (which holds them all down at once) this sends discrete
    presses, which is what a game reads as two separate inputs.
    """
    if event.phase not in (GesturePhase.START, GesturePhase.REPEAT):
        return None
    keys = spec.get("keys")
    if not keys:
        raise ActionError("Action 'sequence' requires 'keys'")
    delay = float(spec.get("delay", 0.04))
    for i, key in enumerate(keys):
        if i and delay > 0:
            time.sleep(delay)
        manager.keyboard.tap(key)
    return _label(spec, " ".join(str(k).upper() for k in keys))


@ActionManager.register("text")
def _text(manager: ActionManager, event: GestureEvent, spec: Mapping[str, Any]):
    if event.phase is not GesturePhase.START:
        return None
    value = str(spec.get("text", ""))
    if not value:
        return None
    manager.keyboard.type_text(value)
    return _label(spec, f"TYPE {value[:16]!r}")


@ActionManager.register("mouse_click")
def _mouse_click(manager: ActionManager, event: GestureEvent, spec: Mapping[str, Any]):
    if event.phase not in (GesturePhase.START, GesturePhase.REPEAT):
        return None
    button = spec.get("button", "left")
    count = int(spec.get("count", 1))
    manager.mouse.click(button, count)
    suffix = "" if count == 1 else f" x{count}"
    return _label(spec, f"{str(button).upper()} CLICK{suffix}")


@ActionManager.register("mouse_hold")
def _mouse_hold(manager: ActionManager, event: GestureEvent, spec: Mapping[str, Any]):
    """Press on start, release on end - i.e. a drag."""
    button = spec.get("button", "left")
    if event.phase is GesturePhase.START:
        manager.mouse.press(button)
        return _label(spec, f"{str(button).upper()} DOWN")
    if event.phase is GesturePhase.END:
        manager.mouse.release(button)
        return _label(spec, f"{str(button).upper()} UP")
    return None


@ActionManager.register("mouse_scroll")
def _mouse_scroll(manager: ActionManager, event: GestureEvent, spec: Mapping[str, Any]):
    if event.phase is GesturePhase.END:
        return None
    if event.phase is GesturePhase.HOLD and not manager._interval_ready(event, spec):
        return None
    dx = float(spec.get("dx", 0.0))
    dy = float(spec.get("dy", 0.0))
    if dx == 0.0 and dy == 0.0:
        return None
    manager.mouse.scroll(dx, dy)
    direction = "UP" if dy > 0 else ("DOWN" if dy < 0 else ("RIGHT" if dx > 0 else "LEFT"))
    return _label(spec, f"SCROLL {direction}")


@ActionManager.register("mouse_move")
def _mouse_move(manager: ActionManager, event: GestureEvent, spec: Mapping[str, Any]):
    if event.phase is GesturePhase.END:
        return None
    if event.phase is GesturePhase.HOLD and not manager._interval_ready(event, spec):
        return None
    dx = float(spec.get("dx", 0.0))
    dy = float(spec.get("dy", 0.0))
    if dx == 0.0 and dy == 0.0:
        return None
    manager.mouse.move_by(dx, dy)
    return _label(spec, f"MOVE {dx:+.0f},{dy:+.0f}")


@ActionManager.register("mode")
def _mode(manager: ActionManager, event: GestureEvent, spec: Mapping[str, Any]):
    if event.phase is not GesturePhase.START:
        return None
    target = str(spec.get("mode", "")).upper()
    if not target or manager.mode_callback is None:
        return None
    manager.mode_callback(target)
    return _label(spec, f"MODE {target}")


@ActionManager.register("toggle")
def _toggle(manager: ActionManager, event: GestureEvent, spec: Mapping[str, Any]):
    if event.phase is not GesturePhase.START:
        return None
    if manager.enable_callback is not None:
        manager.enable_callback(None)
    else:
        manager.set_enabled(not manager.enabled)
    return _label(spec, "TOGGLE INPUT")


@ActionManager.register("enable")
def _enable(manager: ActionManager, event: GestureEvent, spec: Mapping[str, Any]):
    if event.phase is not GesturePhase.START:
        return None
    if manager.enable_callback is not None:
        manager.enable_callback(True)
    else:
        manager.set_enabled(True)
    return _label(spec, "ENABLE")


@ActionManager.register("disable")
def _disable(manager: ActionManager, event: GestureEvent, spec: Mapping[str, Any]):
    if event.phase is not GesturePhase.START:
        return None
    if manager.enable_callback is not None:
        manager.enable_callback(False)
    else:
        manager.set_enabled(False)
    return _label(spec, "DISABLE")


@ActionManager.register("none")
def _none(manager: ActionManager, event: GestureEvent, spec: Mapping[str, Any]):
    if event.phase is not GesturePhase.START:
        return None
    return _label(spec, "-")

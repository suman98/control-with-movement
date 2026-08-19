"""Keyboard output via pynput.

Everything the rest of the app needs is here: name -> key parsing, taps,
holds, combos and a *release everything* safety hatch.
"""

from __future__ import annotations

import logging
from typing import Iterable, List, Optional, Sequence, Set, Union

from pynput.keyboard import Controller, Key, KeyCode

logger = logging.getLogger(__name__)

KeyLike = Union[Key, KeyCode]

# Friendly aliases so the YAML can use whatever the user naturally writes.
_ALIASES = {
    "escape": "esc",
    "return": "enter",
    "control": "ctrl",
    "control_l": "ctrl_l",
    "control_r": "ctrl_r",
    "option": "alt",
    "meta": "cmd",
    "super": "cmd",
    "win": "cmd",
    "windows": "cmd",
    "command": "cmd",
    "arrow_left": "left",
    "arrow_right": "right",
    "arrow_up": "up",
    "arrow_down": "down",
    "left_arrow": "left",
    "right_arrow": "right",
    "up_arrow": "up",
    "down_arrow": "down",
    "pgup": "page_up",
    "pgdn": "page_down",
    "pageup": "page_up",
    "pagedown": "page_down",
    "del": "delete",
    "bksp": "backspace",
    "spacebar": "space",
    "volume_up": "media_volume_up",
    "volume_down": "media_volume_down",
    "mute": "media_volume_mute",
    "play": "media_play_pause",
    "next_track": "media_next",
    "prev_track": "media_previous",
}


class KeyParseError(ValueError):
    """Raised when a config key name cannot be resolved."""


def parse_key(name: Union[str, KeyLike]) -> KeyLike:
    """Resolve ``"space"``, ``"ctrl"``, ``"f5"`` or ``"a"`` to a pynput key."""
    if isinstance(name, (Key, KeyCode)):
        return name
    if not isinstance(name, str) or not name:
        raise KeyParseError(f"Invalid key: {name!r}")

    token = name.strip()
    lowered = token.lower()
    lowered = _ALIASES.get(lowered, lowered)

    special = getattr(Key, lowered, None)
    if isinstance(special, Key):
        return special
    if len(token) == 1:
        return KeyCode.from_char(token)
    if lowered.startswith("vk:"):
        return KeyCode.from_vk(int(lowered[3:], 0))
    raise KeyParseError(
        f"Unknown key name {name!r}. Use a single character, or one of: "
        f"{', '.join(sorted(k for k in dir(Key) if not k.startswith('_')))}"
    )


def parse_keys(spec: Union[str, Sequence[str], None]) -> List[KeyLike]:
    """Parse ``"ctrl+shift+s"`` or ``["ctrl", "shift", "s"]`` into keys."""
    if spec is None:
        return []
    if isinstance(spec, str):
        parts = [p for p in spec.replace(" ", "").split("+") if p] if "+" in spec else [spec]
    else:
        parts = list(spec)
    return [parse_key(part) for part in parts]


class KeyboardController:
    """Thin, safe wrapper around ``pynput.keyboard.Controller``.

    Tracks held keys so a panic stop can release every one of them - a stuck
    modifier is the worst failure mode of a gesture controller.
    """

    def __init__(self, dry_run: bool = False) -> None:
        self.dry_run = dry_run
        self._controller = Controller() if not dry_run else None
        self._held: Set[KeyLike] = set()

    # -- primitives --------------------------------------------------------
    def press(self, key: Union[str, KeyLike]) -> None:
        resolved = parse_key(key)
        if resolved in self._held:
            return                                  # never re-press a held key
        self._held.add(resolved)
        logger.debug("key press %s", resolved)
        if self._controller is not None:
            self._controller.press(resolved)

    def release(self, key: Union[str, KeyLike]) -> None:
        resolved = parse_key(key)
        self._held.discard(resolved)
        logger.debug("key release %s", resolved)
        if self._controller is not None:
            self._controller.release(resolved)

    def tap(self, key: Union[str, KeyLike]) -> None:
        resolved = parse_key(key)
        logger.debug("key tap %s", resolved)
        if self._controller is not None:
            self._controller.press(resolved)
            self._controller.release(resolved)

    def hotkey(self, keys: Union[str, Sequence[str]]) -> None:
        """Press a combo in order, release in reverse order."""
        resolved = parse_keys(keys)
        if not resolved:
            return
        logger.debug("hotkey %s", resolved)
        if self._controller is None:
            return
        pressed: List[KeyLike] = []
        try:
            for key in resolved:
                self._controller.press(key)
                pressed.append(key)
        finally:
            for key in reversed(pressed):
                self._controller.release(key)

    def type_text(self, text: str) -> None:
        logger.debug("type %r", text)
        if self._controller is not None:
            self._controller.type(text)

    # -- safety ------------------------------------------------------------
    @property
    def held_keys(self) -> Iterable[KeyLike]:
        return tuple(self._held)

    def release_all(self) -> None:
        """Release every key this controller is holding. Never raises."""
        for key in tuple(self._held):
            try:
                if self._controller is not None:
                    self._controller.release(key)
            except Exception:  # pragma: no cover - platform dependent
                logger.exception("Failed to release %s", key)
        self._held.clear()

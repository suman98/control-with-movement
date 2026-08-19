"""Input generation layer.

Turns gesture events into real keyboard/mouse events via pynput. Knows nothing
about MediaPipe or cameras.
"""

from .action_manager import ActionError, ActionManager
from .keyboard import KeyboardController, KeyParseError, parse_key, parse_keys
from .mouse import (
    MouseConfig,
    MouseController,
    VirtualMouse,
    detect_screen_size,
    parse_button,
)

__all__ = [
    "ActionError",
    "ActionManager",
    "KeyboardController",
    "KeyParseError",
    "parse_key",
    "parse_keys",
    "MouseConfig",
    "MouseController",
    "VirtualMouse",
    "detect_screen_size",
    "parse_button",
]

"""Subway Runner - an endless runner driven by the VisionControl gesture config.

Layering mirrors the main application: :mod:`game.world` is the simulation and
imports nothing heavy, :mod:`game.renderer` only draws, :mod:`game.controls`
only translates input.
"""

from .controls import KEY_COMMANDS, InputSource, KeyboardSource, VisionSource, commands_from_spec
from .world import Command, Game, GameState, Kind, Obstacle, Player

__all__ = [
    "Command",
    "Game",
    "GameState",
    "Kind",
    "Obstacle",
    "Player",
    "InputSource",
    "KeyboardSource",
    "VisionSource",
    "KEY_COMMANDS",
    "commands_from_spec",
]

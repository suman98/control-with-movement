#!/usr/bin/env python3
"""Subway Runner - the game VisionControl's gesture config was written for.

    python play.py                  # arrow keys (what VisionControl presses)
    python play.py --vision         # camera drives the game directly

Two ways to play, one config:

* **Two processes.** Run ``python main.py --config config/subway_surfers.json``
  in one terminal and ``python play.py`` in another. VisionControl presses real
  arrow keys, the game receives them like any other application. This is the
  setup the config is written for - and it works with *any* game, not just this
  one. The game window must have focus, and the OS must allow input generation
  (macOS: Accessibility permission).

* **One process** (``--vision``). The camera, MediaPipe and the gesture engine
  run inside the game and feed it commands directly. Same config, same
  gestures, but no OS input is generated - so it needs no special permission,
  and it cannot type into whatever window happens to be focused.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from typing import List, Optional

import pygame

from config_loader import load_config
from game.controls import KEY_COMMANDS, KeyboardSource, VisionSource
from game.renderer import Renderer
from game.world import Command, Game

logger = logging.getLogger("subway-runner")

DEFAULT_CONFIG = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "config", "subway_surfers.json"
)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="subway-runner", description="Endless runner for VisionControl."
    )
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="gesture config to read")
    parser.add_argument(
        "--vision", action="store_true",
        help="run the camera and gesture engine inside the game (no OS input events)",
    )
    parser.add_argument("--no-preview", action="store_true", help="hide the camera inset")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=600)
    parser.add_argument("--fullscreen", action="store_true")
    parser.add_argument("--seed", type=int, default=None, help="fixed obstacle sequence")
    parser.add_argument("--log-level", default="WARNING")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.WARNING),
        format="%(levelname)-7s %(name)s: %(message)s",
    )

    try:
        config = load_config(args.config)
    except Exception as exc:
        logger.error("Configuration error: %s", exc)
        return 2

    # The config's own key mappings decide which key does what in the game, so
    # remapping the JSON remaps both the gestures and the keyboard fallback.
    key_map = dict(KEY_COMMANDS)
    keyboard = KeyboardSource(key_map)

    vision: Optional[VisionSource] = None
    if args.vision:
        try:
            vision = VisionSource(config, preview=not args.no_preview).start()
        except Exception as exc:
            logger.error("Could not start vision input: %s", exc)
            return 3

    pygame.init()
    pygame.display.set_caption("Subway Runner - VisionControl")
    flags = pygame.FULLSCREEN if args.fullscreen else 0
    pygame.display.set_mode((args.width, args.height), flags)
    clock = pygame.time.Clock()

    game = Game(seed=args.seed)
    renderer = Renderer((args.width, args.height))
    last_command: Optional[Command] = None
    running = True

    try:
        while running:
            dt = clock.tick(60) / 1000.0

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    name = pygame.key.name(event.key)
                    if name in ("escape", "q"):
                        running = False
                    elif name == "r":
                        game.restart()
                    else:
                        keyboard.feed_key(name)

            commands: List[Command] = keyboard.poll()
            if vision is not None:
                commands.extend(vision.poll())
            for command in commands:
                game.handle(command)
                last_command = command

            game.update(dt)

            renderer.draw(
                game,
                source_name="vision" if vision else "keyboard",
                source_status=(vision.status() if vision else "arrow keys"),
                gesture=(vision.gesture if vision else ""),
                confidence=(vision.confidence if vision else 0.0),
                preview=(vision.latest_frame() if vision else None),
                last_command=last_command,
            )
            pygame.display.flip()
    except KeyboardInterrupt:
        pass
    finally:
        if vision is not None:
            vision.close()
        pygame.quit()
    return 0


if __name__ == "__main__":
    sys.exit(main())

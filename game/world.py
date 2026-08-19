"""Endless-runner game logic. No pygame, no MediaPipe - pure simulation.

Keeping this module free of rendering and input makes the rules testable
without a display, which is how the collision and fairness rules below are
verified.

Coordinate system
-----------------
``x``  lane axis, one unit per lane, lane 0 is the centre.
``y``  height above the track, 0 = on the ground.
``z``  distance ahead of the player. The player sits at ``z = 0`` and the world
       moves towards them, so ``z`` only ever decreases.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple


class Command(str, Enum):
    """What the player asked for, whatever the input device was."""

    LANE_LEFT = "lane_left"
    LANE_RIGHT = "lane_right"
    JUMP = "jump"
    DUCK = "duck"
    HOVERBOARD = "hoverboard"


class Kind(str, Enum):
    BARRIER = "barrier"      # low: jump over it
    HIGH_BAR = "high_bar"    # high: duck under it
    TRAIN = "train"          # solid: change lane
    COIN = "coin"


# -- tuning ------------------------------------------------------------------
LANES = (-1, 0, 1)

START_SPEED = 9.0
MAX_SPEED = 26.0
ACCELERATION = 0.32          # units per second, per second

JUMP_DURATION = 0.72         # matches the gesture cooldown in the vision config
JUMP_HEIGHT = 1.65
DUCK_DURATION = 0.60
LANE_SLIDE_TIME = 0.13
HOVERBOARD_TIME = 4.0

PLAYER_DEPTH = 0.9
PLAYER_HEIGHT = 1.7
DUCK_HEIGHT = 0.85
BARRIER_CLEAR = 0.75         # player must be this high to clear a barrier
BAR_UNDERSIDE = 1.05         # player must be below this to pass a high bar

SPAWN_Z = 78.0               # how far ahead waves appear
DESPAWN_Z = -8.0

COIN_VALUE = 10
DISTANCE_POINTS = 1.0        # score per unit travelled


@dataclass
class Obstacle:
    kind: Kind
    lane: int
    z: float
    depth: float = 0.9
    width: float = 0.86
    height: float = 1.0
    collected: bool = False

    @property
    def half_depth(self) -> float:
        return self.depth * 0.5


@dataclass
class Player:
    lane: int = 0
    slide_from: int = 0
    slide_t: float = 1.0          # 1.0 = settled in `lane`
    jump_t: float = -1.0          # < 0 = grounded
    duck_t: float = -1.0          # < 0 = upright
    board_t: float = -1.0         # < 0 = no hoverboard

    # -- derived state -----------------------------------------------------
    @property
    def x(self) -> float:
        """Visual lane position, interpolated during a slide."""
        if self.slide_t >= 1.0:
            return float(self.lane)
        eased = self.slide_t * self.slide_t * (3.0 - 2.0 * self.slide_t)
        return self.slide_from + (self.lane - self.slide_from) * eased

    @property
    def height(self) -> float:
        """Height of the player's feet above the track."""
        if self.jump_t < 0.0:
            return 0.0
        phase = min(self.jump_t / JUMP_DURATION, 1.0)
        return 4.0 * JUMP_HEIGHT * phase * (1.0 - phase)

    @property
    def airborne(self) -> bool:
        return self.jump_t >= 0.0

    @property
    def ducking(self) -> bool:
        return self.duck_t >= 0.0

    @property
    def hoverboard(self) -> bool:
        return self.board_t >= 0.0

    @property
    def top(self) -> float:
        """Height of the player's head."""
        return self.height + (DUCK_HEIGHT if self.ducking else PLAYER_HEIGHT)

    @property
    def collision_lane(self) -> int:
        """The lane the player is judged to be in mid-slide.

        Rounded to the nearest lane rather than covering both, so committing to
        a dodge gets you out of the way immediately.
        """
        return int(round(self.x))


@dataclass
class GameState:
    """Everything the renderer needs to draw a frame."""

    player: Player = field(default_factory=Player)
    obstacles: List[Obstacle] = field(default_factory=list)
    speed: float = START_SPEED
    distance: float = 0.0
    coins: int = 0
    score: float = 0.0
    best: float = 0.0
    alive: bool = True
    started: bool = False
    crash_kind: Optional[Kind] = None
    elapsed: float = 0.0


class Game:
    """The simulation. Feed it commands and a time delta; read :attr:`state`."""

    def __init__(self, seed: Optional[int] = None) -> None:
        self._rng = random.Random(seed)
        self._seed = seed
        self.state = GameState()
        self._next_spawn = 34.0
        self._wave_extent = 0.0
        self.events: List[Tuple[str, Optional[Obstacle]]] = []

    # -- lifecycle ---------------------------------------------------------
    def restart(self) -> None:
        best = self.state.best
        self._rng = random.Random(self._seed)
        self.state = GameState(best=best)
        self._next_spawn = 34.0
        self.events = []

    # -- input -------------------------------------------------------------
    def handle(self, command: Command) -> None:
        """Apply one input command.

        Commands are discrete *taps*, never held keys: the vision controller
        emits one key press per gesture, so a duck lasts a fixed time rather
        than "while the key is down".
        """
        state = self.state
        if not state.alive:
            return
        state.started = True
        player = state.player

        if command is Command.LANE_LEFT or command is Command.LANE_RIGHT:
            step = -1 if command is Command.LANE_LEFT else 1
            target = player.lane + step
            if target < LANES[0] or target > LANES[-1]:
                return
            player.slide_from = int(round(player.x))
            player.lane = target
            player.slide_t = 0.0
        elif command is Command.JUMP:
            if not player.airborne:
                player.jump_t = 0.0
                player.duck_t = -1.0        # a jump cancels a roll
        elif command is Command.DUCK:
            if not player.ducking:
                player.duck_t = 0.0
                if player.airborne:
                    player.jump_t = -1.0    # dive back down
        elif command is Command.HOVERBOARD:
            player.board_t = 0.0

    # -- simulation --------------------------------------------------------
    def update(self, dt: float) -> List[Tuple[str, Optional[Obstacle]]]:
        """Advance by ``dt`` seconds. Returns the events of this step."""
        self.events = []
        state = self.state
        dt = max(0.0, min(float(dt), 0.1))       # clamp: a stall must not teleport
        if not state.alive or not state.started:
            self._tick_player(dt)
            return self.events

        state.elapsed += dt
        state.speed = min(MAX_SPEED, state.speed + ACCELERATION * dt)
        travelled = state.speed * dt
        state.distance += travelled
        state.score += travelled * DISTANCE_POINTS

        self._tick_player(dt)

        for obstacle in state.obstacles:
            obstacle.z -= travelled
        self._collide()
        state.obstacles = [
            o for o in state.obstacles if o.z > DESPAWN_Z and not o.collected
        ]

        while state.distance + SPAWN_Z >= self._next_spawn:
            # A wave's own length has to be part of the spacing, otherwise a
            # long wave (a 9-unit train, or a template that reaches 11 units
            # back) can interleave with the next one and form a wall with no
            # way through. Each wave reports how much track it occupies.
            extent = self._spawn_wave(self._next_spawn - state.distance)
            reaction_gap = max(13.0, state.speed * 0.85) + self._rng.uniform(-1.5, 4.0)
            self._next_spawn += extent + reaction_gap

        state.best = max(state.best, state.score)
        return self.events

    def _tick_player(self, dt: float) -> None:
        player = self.state.player
        if player.slide_t < 1.0:
            player.slide_t = min(1.0, player.slide_t + dt / LANE_SLIDE_TIME)
        if player.jump_t >= 0.0:
            player.jump_t += dt
            if player.jump_t >= JUMP_DURATION:
                player.jump_t = -1.0
        if player.duck_t >= 0.0:
            player.duck_t += dt
            if player.duck_t >= DUCK_DURATION:
                player.duck_t = -1.0
        if player.board_t >= 0.0:
            player.board_t += dt
            if player.board_t >= HOVERBOARD_TIME:
                player.board_t = -1.0

    # -- collision ---------------------------------------------------------
    def _overlaps(self, obstacle: Obstacle) -> bool:
        if obstacle.lane != self.state.player.collision_lane:
            return False
        return abs(obstacle.z) < (obstacle.half_depth + PLAYER_DEPTH * 0.5)

    def clears(self, obstacle: Obstacle) -> bool:
        """Whether the player's current pose gets them past this obstacle."""
        player = self.state.player
        if obstacle.kind is Kind.BARRIER:
            return player.height >= BARRIER_CLEAR
        if obstacle.kind is Kind.HIGH_BAR:
            return player.top <= BAR_UNDERSIDE
        return False                       # trains are solid

    def _collide(self) -> None:
        state = self.state
        for obstacle in state.obstacles:
            if obstacle.collected or not self._overlaps(obstacle):
                continue
            if obstacle.kind is Kind.COIN:
                obstacle.collected = True
                state.coins += 1
                state.score += COIN_VALUE
                self.events.append(("coin", obstacle))
                continue
            if self.clears(obstacle):
                continue
            if state.player.hoverboard:
                obstacle.collected = True      # smashed through
                self.events.append(("smash", obstacle))
                continue
            state.alive = False
            state.crash_kind = obstacle.kind
            self.events.append(("crash", obstacle))
            return

    # -- spawning ----------------------------------------------------------
    def _add(self, kind: Kind, lane: int, z: float, base_z: float = 0.0) -> None:
        sizes = {
            Kind.BARRIER: (1.1, 0.86, 0.7),
            Kind.HIGH_BAR: (0.9, 0.86, 2.6),
            Kind.TRAIN: (9.0, 0.9, 2.5),
            Kind.COIN: (0.4, 0.4, 0.4),
        }
        depth, width, height = sizes[kind]
        self.state.obstacles.append(
            Obstacle(kind=kind, lane=lane, z=z, depth=depth, width=width, height=height)
        )
        if kind is not Kind.COIN:      # coins may sit between waves, hazards may not
            self._wave_extent = max(self._wave_extent, (z - base_z) + depth * 0.5)

    def _coin_run(self, lane: int, z: float, count: int = 5) -> None:
        for i in range(count):
            self._add(Kind.COIN, lane, z + i * 1.7)

    def _spawn_wave(self, z: float) -> float:
        """Spawn one wave; returns how much track it occupies.

        Every template leaves a survivable route by construction - a wall of
        three trains can never appear - so a death is always the player's.
        """
        rng = self._rng
        self._wave_extent = 0.0
        lanes = list(LANES)
        rng.shuffle(lanes)
        a, b, c = lanes
        template = rng.choices(
            ("single", "train", "duck_wall", "jump_wall", "two_trains",
             "two_barriers", "coins", "mixed"),
            weights=(18, 16, 10, 10, 12, 12, 12, 10),
            k=1,
        )[0]

        if template == "single":
            self._add(Kind.BARRIER, a, z, z)
            self._coin_run(b, z + 2.0, 4)
        elif template == "train":
            self._add(Kind.TRAIN, a, z, z)
            self._coin_run(b, z, 5)
        elif template == "duck_wall":
            for lane in LANES:
                self._add(Kind.HIGH_BAR, lane, z, z)
            self._coin_run(b, z + 6.0, 4)
        elif template == "jump_wall":
            for lane in LANES:
                self._add(Kind.BARRIER, lane, z, z)
            self._coin_run(b, z + 6.0, 4)
        elif template == "two_trains":
            self._add(Kind.TRAIN, a, z, z)
            self._add(Kind.TRAIN, b, z + rng.uniform(-1.5, 1.5), z)
            self._coin_run(c, z, 5)
        elif template == "two_barriers":
            self._add(Kind.BARRIER, a, z, z)
            self._add(Kind.BARRIER, b, z, z)
            self._coin_run(c, z, 4)
        elif template == "coins":
            self._coin_run(a, z, rng.randint(4, 7))
        else:  # mixed: a train to dodge, then something to jump or duck
            self._add(Kind.TRAIN, a, z, z)
            second = Kind.BARRIER if rng.random() < 0.5 else Kind.HIGH_BAR
            self._add(second, b, z + 11.0, z)
            self._add(second, c, z + 11.0, z)
            self._coin_run(b, z + 1.0, 3)
        return self._wave_extent

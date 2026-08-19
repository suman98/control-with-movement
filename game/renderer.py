"""Pseudo-3D pygame renderer for the runner.

Pure presentation: it reads a :class:`~game.world.GameState` and draws it. All
world coordinates go through :meth:`Renderer.project`, a single perspective
divide, which is what gives the track, obstacles and player a consistent sense
of depth without any real 3D machinery.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import pygame

from game.world import Command, Game, GameState, Kind, LANES, Obstacle, Player

# -- palette -----------------------------------------------------------------
SKY_TOP = (28, 26, 62)
SKY_BOTTOM = (240, 138, 90)
GROUND = (38, 36, 52)
TRACK = (56, 54, 74)
TRACK_EDGE = (120, 116, 150)
SLEEPER = (72, 68, 92)
RAIL = (150, 150, 170)
PILLAR = (46, 44, 66)
PILLAR_LIT = (70, 66, 96)

BARRIER_A = (236, 92, 74)
BARRIER_B = (250, 224, 210)
BAR_COLOR = (250, 196, 84)
TRAIN_BODY = (86, 130, 200)
TRAIN_DARK = (58, 92, 152)
TRAIN_WINDOW = (198, 230, 250)
COIN_OUTER = (255, 208, 66)
COIN_INNER = (255, 240, 168)

PLAYER_BODY = (86, 216, 190)
PLAYER_DARK = (44, 160, 148)
PLAYER_SKIN = (250, 214, 178)
BOARD_GLOW = (150, 230, 255)

TEXT = (245, 244, 250)
TEXT_DIM = (170, 168, 190)
ACCENT = (255, 205, 96)
DANGER = (240, 96, 96)
OK = (120, 230, 150)


@dataclass
class Camera:
    focal: float = 520.0
    height: float = 2.6      # eye height above the track
    back: float = 5.5        # how far behind the player the camera sits
    horizon: float = 0.34    # fraction of the screen height


class Renderer:
    def __init__(self, size: Tuple[int, int] = (960, 600), camera: Optional[Camera] = None):
        self.width, self.height = size
        self.camera = camera or Camera()
        self.screen = pygame.display.get_surface()
        self.font_big = pygame.font.Font(None, 64)
        self.font = pygame.font.Font(None, 30)
        self.font_small = pygame.font.Font(None, 22)
        self._sky = self._build_sky()
        self._flash: List[Tuple[str, float]] = []

    # -- geometry ----------------------------------------------------------
    @property
    def horizon_y(self) -> float:
        return self.height * self.camera.horizon

    def project(self, x: float, y: float, z: float) -> Optional[Tuple[float, float, float]]:
        """World (lane units, height, depth) -> screen (px, py, scale)."""
        depth = z + self.camera.back
        if depth <= 0.35:
            return None
        scale = self.camera.focal / depth
        px = self.width * 0.5 + x * scale
        py = self.horizon_y + (self.camera.height - y) * scale
        return px, py, scale

    def _build_sky(self) -> pygame.Surface:
        sky = pygame.Surface((1, self.height))
        horizon = max(1, int(self.horizon_y))
        for y in range(self.height):
            t = min(1.0, y / horizon) if y < horizon else 1.0
            t = t ** 1.6
            color = tuple(int(a + (b - a) * t) for a, b in zip(SKY_TOP, SKY_BOTTOM))
            sky.set_at((0, y), color)
        return pygame.transform.scale(sky, (self.width, self.height))

    # -- frame -------------------------------------------------------------
    def draw(self, game: Game, source_name: str, source_status: str,
             gesture: str = "", confidence: float = 0.0,
             preview=None, last_command: Optional[Command] = None) -> None:
        state = game.state
        surface = self.screen
        surface.blit(self._sky, (0, 0))
        self._draw_ground(surface, state)
        self._draw_pillars(surface, state)
        self._draw_track(surface, state)

        for obstacle in sorted(state.obstacles, key=lambda o: -o.z):
            self._draw_obstacle(surface, obstacle, state)
        self._draw_player(surface, state)

        self._draw_hud(surface, state, source_name, source_status, gesture, confidence)
        if preview is not None:
            self._draw_preview(surface, preview)
        if last_command is not None:
            self._draw_command_flash(surface, last_command)
        if not state.started:
            self._banner(surface, "SUBWAY RUNNER", "jump, duck or step to start")
        elif not state.alive:
            self._banner(
                surface,
                "GAME OVER",
                f"score {int(state.score)}   -   press R to run again",
                color=DANGER,
            )

    # -- scenery -----------------------------------------------------------
    def _draw_ground(self, surface: pygame.Surface, state: GameState) -> None:
        pygame.draw.rect(
            surface, GROUND,
            pygame.Rect(0, int(self.horizon_y), self.width, self.height - int(self.horizon_y)),
        )

    def _draw_track(self, surface: pygame.Surface, state: GameState) -> None:
        half = len(LANES) / 2.0
        far, near = 120.0, -self.camera.back + 0.5
        corners = []
        for x in (-half, half):
            for z in (far, near):
                corners.append((x, z))
        quad = []
        for x, z in ((-half, far), (half, far), (half, near), (-half, near)):
            point = self.project(x, 0.0, z)
            if point:
                quad.append((point[0], point[1]))
        if len(quad) == 4:
            pygame.draw.polygon(surface, TRACK, quad)

        # sleepers, spaced in world units so they scroll at the world's speed
        spacing = 4.0
        offset = state.distance % spacing
        for i in range(40):
            z = i * spacing - offset
            a = self.project(-half, 0.0, z)
            b = self.project(half, 0.0, z)
            c = self.project(half, 0.0, z + 0.9)
            d = self.project(-half, 0.0, z + 0.9)
            if not (a and b and c and d):
                continue
            pygame.draw.polygon(
                surface, SLEEPER,
                [(a[0], a[1]), (b[0], b[1]), (c[0], c[1]), (d[0], d[1])],
            )

        # lane dividers and rails
        for x in (-half, -0.5, 0.5, half):
            far_p = self.project(x, 0.0, far)
            near_p = self.project(x, 0.0, near)
            if far_p and near_p:
                color = TRACK_EDGE if abs(x) > 1.0 else RAIL
                width = 3 if abs(x) > 1.0 else 2
                pygame.draw.line(
                    surface, color, (far_p[0], far_p[1]), (near_p[0], near_p[1]), width
                )

    def _draw_pillars(self, surface: pygame.Surface, state: GameState) -> None:
        spacing = 14.0
        offset = state.distance % spacing
        for i in range(9):
            z = i * spacing - offset
            for side in (-1, 1):
                x = side * 2.9
                base = self.project(x, 0.0, z)
                top = self.project(x, 5.4, z)
                if not (base and top):
                    continue
                width = max(2, int(0.55 * base[2]))
                rect = pygame.Rect(0, 0, width, max(1, int(base[1] - top[1])))
                rect.midbottom = (int(base[0]), int(base[1]))
                pygame.draw.rect(surface, PILLAR, rect)
                pygame.draw.rect(surface, PILLAR_LIT, rect, max(1, width // 8))

    # -- obstacles ---------------------------------------------------------
    def _box(self, surface: pygame.Surface, lane: float, z: float, depth: float,
             width: float, y0: float, y1: float,
             front: Tuple[int, int, int], side: Tuple[int, int, int]) -> Optional[pygame.Rect]:
        """Draw an axis-aligned box: near face plus the visible top/side face."""
        near_z, far_z = z - depth * 0.5, z + depth * 0.5
        pts_near = [
            self.project(lane - width, y0, near_z), self.project(lane + width, y0, near_z),
            self.project(lane + width, y1, near_z), self.project(lane - width, y1, near_z),
        ]
        pts_far = [
            self.project(lane - width, y0, far_z), self.project(lane + width, y0, far_z),
            self.project(lane + width, y1, far_z), self.project(lane - width, y1, far_z),
        ]
        if not all(pts_near) or not all(pts_far):
            return None
        near = [(p[0], p[1]) for p in pts_near]      # type: ignore[index]
        far = [(p[0], p[1]) for p in pts_far]        # type: ignore[index]
        pygame.draw.polygon(surface, side, [far[3], far[2], near[2], near[3]])   # top
        pygame.draw.polygon(surface, side, [far[0], far[3], near[3], near[0]])   # left
        pygame.draw.polygon(surface, side, [far[1], far[2], near[2], near[1]])   # right
        pygame.draw.polygon(surface, front, near)
        pygame.draw.polygon(surface, (0, 0, 0), near, 1)
        xs = [p[0] for p in near]
        ys = [p[1] for p in near]
        return pygame.Rect(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))

    def _draw_obstacle(self, surface: pygame.Surface, ob: Obstacle, state: GameState) -> None:
        lane = float(ob.lane)
        if ob.kind is Kind.COIN:
            point = self.project(lane, 1.05, ob.z)
            if not point:
                return
            px, py, scale = point
            radius = max(2, int(0.18 * scale))
            spin = abs(math.cos((state.elapsed * 4.0) + ob.z))
            pygame.draw.ellipse(
                surface, COIN_OUTER,
                pygame.Rect(px - radius * spin, py - radius, radius * 2 * spin, radius * 2),
            )
            if radius > 4:
                pygame.draw.ellipse(
                    surface, COIN_INNER,
                    pygame.Rect(px - radius * 0.5 * spin, py - radius * 0.5,
                                radius * spin, radius),
                )
            return

        if ob.kind is Kind.BARRIER:
            rect = self._box(surface, lane, ob.z, ob.depth, ob.width * 0.5,
                             0.0, ob.height, BARRIER_A, (180, 66, 56))
            if rect and rect.width > 12:                       # hazard stripes
                stripe = max(3, rect.width // 6)
                for i in range(0, rect.width, stripe * 2):
                    pygame.draw.rect(
                        surface, BARRIER_B,
                        pygame.Rect(rect.x + i, rect.centery, min(stripe, rect.width - i),
                                    max(2, rect.height // 3)),
                    )
        elif ob.kind is Kind.HIGH_BAR:
            self._box(surface, lane, ob.z, ob.depth, ob.width * 0.5,
                      1.05, ob.height, BAR_COLOR, (196, 150, 60))
            for side in (-1, 1):                               # legs
                self._box(surface, lane + side * ob.width * 0.45, ob.z, ob.depth * 0.6,
                          0.06, 0.0, 1.05, (196, 150, 60), (150, 112, 44))
        elif ob.kind is Kind.TRAIN:
            rect = self._box(surface, lane, ob.z, ob.depth, ob.width * 0.5,
                             0.0, ob.height, TRAIN_BODY, TRAIN_DARK)
            if rect and rect.width > 20:                       # windscreen
                window = pygame.Rect(0, 0, int(rect.width * 0.62), int(rect.height * 0.3))
                window.center = (rect.centerx, rect.y + int(rect.height * 0.3))
                pygame.draw.rect(surface, TRAIN_WINDOW, window, border_radius=3)

    # -- player ------------------------------------------------------------
    def _draw_player(self, surface: pygame.Surface, state: GameState) -> None:
        player = state.player
        base = self.project(player.x, 0.0, 0.0)
        if not base:
            return
        _, ground_y, scale = base
        feet = self.project(player.x, player.height, 0.0)
        if not feet:
            return
        px, py, _ = feet
        body_h = (0.85 if player.ducking else 1.7) * scale
        body_w = (0.62 if player.ducking else 0.46) * scale

        shadow_w = max(6, int(body_w * (1.0 - min(player.height / 2.4, 0.6))))
        pygame.draw.ellipse(
            surface, (20, 18, 32),
            pygame.Rect(px - shadow_w, ground_y - shadow_w * 0.18, shadow_w * 2, shadow_w * 0.36),
        )

        if player.hoverboard:
            glow = int(body_w * 1.5)
            board = pygame.Rect(px - glow, py - glow * 0.14, glow * 2, glow * 0.3)
            pygame.draw.ellipse(surface, BOARD_GLOW, board)
            pygame.draw.ellipse(surface, (255, 255, 255), board, 2)

        head_r = max(3, int(0.22 * scale))
        torso = pygame.Rect(0, 0, int(body_w * 1.2), int(body_h - head_r * 1.6))
        torso.midbottom = (int(px), int(py))
        pygame.draw.rect(surface, PLAYER_BODY, torso, border_radius=max(2, int(scale * 0.12)))
        pygame.draw.rect(surface, PLAYER_DARK, torso, 2, border_radius=max(2, int(scale * 0.12)))
        pygame.draw.circle(surface, PLAYER_SKIN, (int(px), int(torso.top - head_r * 0.7)), head_r)

        if not player.ducking:                                  # running arms
            swing = math.sin(state.elapsed * 14.0) * scale * 0.18
            for side in (-1, 1):
                start = (px + side * torso.width * 0.5, torso.top + torso.height * 0.35)
                end = (start[0] + side * scale * 0.18, start[1] + scale * 0.3 + side * swing)
                pygame.draw.line(surface, PLAYER_DARK, start, end, max(2, int(scale * 0.07)))

    # -- HUD ---------------------------------------------------------------
    def _panel(self, surface: pygame.Surface, rect: pygame.Rect, alpha: int = 150) -> None:
        panel = pygame.Surface(rect.size, pygame.SRCALPHA)
        panel.fill((12, 10, 24, alpha))
        surface.blit(panel, rect.topleft)

    def _draw_hud(self, surface: pygame.Surface, state: GameState, source_name: str,
                  source_status: str, gesture: str, confidence: float) -> None:
        rect = pygame.Rect(14, 14, 250, 108)
        self._panel(surface, rect)
        surface.blit(self.font.render(f"{int(state.score):,}", True, TEXT), (28, 24))
        surface.blit(self.font_small.render("SCORE", True, TEXT_DIM), (28, 52))
        surface.blit(self.font_small.render(f"COINS  {state.coins}", True, ACCENT), (28, 76))
        surface.blit(
            self.font_small.render(f"SPEED  {state.speed:4.1f}", True, TEXT_DIM), (28, 96)
        )

        right = pygame.Rect(self.width - 264, 14, 250, 74)
        self._panel(surface, right)
        surface.blit(
            self.font_small.render(f"INPUT  {source_name.upper()}", True, OK),
            (right.x + 14, right.y + 12),
        )
        surface.blit(
            self.font_small.render(source_status[:30], True, TEXT_DIM),
            (right.x + 14, right.y + 32),
        )
        if gesture:
            surface.blit(
                self.font_small.render(f"{gesture}  {confidence:.2f}", True, ACCENT),
                (right.x + 14, right.y + 52),
            )

        if state.player.hoverboard:
            remaining = max(0.0, 4.0 - state.player.board_t)
            text = self.font.render(f"HOVERBOARD  {remaining:.1f}s", True, BOARD_GLOW)
            surface.blit(text, (self.width // 2 - text.get_width() // 2, 24))

    def _draw_command_flash(self, surface: pygame.Surface, command: Command) -> None:
        text = self.font_small.render(command.value.replace("_", " ").upper(), True, TEXT)
        rect = text.get_rect()
        rect.midbottom = (self.width // 2, self.height - 18)
        box = rect.inflate(24, 12)
        self._panel(surface, box, alpha=130)
        surface.blit(text, rect)

    def _draw_preview(self, surface: pygame.Surface, frame) -> None:
        """Blit the annotated camera frame into the corner (BGR ndarray)."""
        height, width = frame.shape[:2]
        target_w = 236
        target_h = int(height * target_w / width)
        small = pygame.image.frombuffer(
            frame[:, :, ::-1].copy().tobytes(), (width, height), "RGB"
        )
        small = pygame.transform.smoothscale(small, (target_w, target_h))
        pos = (self.width - target_w - 14, self.height - target_h - 14)
        surface.blit(small, pos)
        pygame.draw.rect(
            surface, TEXT_DIM, pygame.Rect(pos[0], pos[1], target_w, target_h), 1
        )

    def _banner(self, surface: pygame.Surface, title: str, subtitle: str,
                color: Tuple[int, int, int] = TEXT) -> None:
        overlay = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        overlay.fill((8, 6, 18, 140))
        surface.blit(overlay, (0, 0))
        head = self.font_big.render(title, True, color)
        sub = self.font.render(subtitle, True, TEXT_DIM)
        surface.blit(head, (self.width // 2 - head.get_width() // 2, self.height // 2 - 60))
        surface.blit(sub, (self.width // 2 - sub.get_width() // 2, self.height // 2 + 6))

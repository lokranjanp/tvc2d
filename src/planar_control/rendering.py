from __future__ import annotations

from math import cos, sin

import numpy as np
from gymnasium.error import DependencyNotInstalled
from numpy.typing import NDArray

from .scenarios import (
    ARENA_HEIGHT,
    ARENA_WIDTH,
    POINT_TOLERANCE,
    STATION_RADIUS,
    TRACK_RADIUS,
    WAYPOINT_RADIUS,
    Scenario,
)

try:
    import pygame
except ImportError as error:
    raise DependencyNotInstalled("Install the preview extra with pip install -e '.[preview]'.") from error

SCALE = 48
LEFT = 32
TOP = 66
ARENA = pygame.Rect(LEFT, TOP, int(ARENA_WIDTH * SCALE), int(ARENA_HEIGHT * SCALE))
SIZE = (ARENA.right + LEFT, ARENA.bottom + 72)

BACKGROUND = (14, 21, 32)
FLOOR = (23, 34, 49)
CORRIDOR = (31, 53, 70)
GRID = (36, 49, 65)
OUTLINE = (70, 91, 111)
TEXT = (234, 242, 250)
MUTED = (153, 174, 194)
TARGET = (100, 226, 203)
MARKER = (254, 191, 95)
FAILURE = (254, 145, 136)

OUTCOME_LABELS = {
    "success": "Complete",
    "timeout": "Time limit reached",
    "off_path": "Left the path corridor",
    "left_station": "Left the station circle",
    "out_of_bounds": "Left the arena",
}


def _pixel(x: float, y: float) -> tuple[int, int]:
    return round(ARENA.left + x * SCALE), round(ARENA.bottom - y * SCALE)


def paint_arena(surface: pygame.Surface) -> None:
    surface.fill(FLOOR, ARENA)
    for x in range(1, int(ARENA_WIDTH)):
        pygame.draw.line(surface, GRID, _pixel(x, 0), _pixel(x, ARENA_HEIGHT))
    for y in range(1, int(ARENA_HEIGHT)):
        pygame.draw.line(surface, GRID, _pixel(0, y), _pixel(ARENA_WIDTH, y))
    pygame.draw.rect(surface, OUTLINE, ARENA, width=1)


class ArenaRenderer:
    def __init__(self, scenario: Scenario, mode: str, fps: int):
        self._scenario = scenario
        self._fps = fps
        self.closed = False
        self._screen: pygame.Surface | None = None
        if mode == "human":
            pygame.display.init()
            self._screen = pygame.display.set_mode(SIZE)
            pygame.display.set_caption("Planar Control")
        pygame.font.init()
        self._clock = pygame.time.Clock()
        self._surface = pygame.Surface(SIZE)
        self._background = pygame.Surface(SIZE)
        self._font = pygame.font.Font(None, 22)
        self._title_font = pygame.font.Font(None, 34)
        self._target_pixels = tuple(_pixel(*target) for target in scenario.targets)
        self._draw_background()

    def _draw_background(self) -> None:
        surface = self._background
        surface.fill(BACKGROUND)
        paint_arena(surface)
        surface.blit(self._title_font.render(self._scenario.title, True, TEXT), (LEFT, 23))
        controls = "R  Restart    |    Esc  Exit"
        surface.blit(self._font.render(controls, True, MUTED), (LEFT, ARENA.bottom + 44))

    def _draw_targets(self, index: int) -> None:
        surface = self._surface
        targets = self._target_pixels
        active = targets[index]
        if self._scenario.is_route:
            route = (_pixel(*self._scenario.start[:2]), *targets)
            start = route[index]
            radius = round(TRACK_RADIUS * SCALE)
            pygame.draw.line(surface, CORRIDOR, start, active, width=2 * radius)
            pygame.draw.circle(surface, CORRIDOR, start, radius)
            pygame.draw.circle(surface, CORRIDOR, active, radius)
            pygame.draw.lines(surface, OUTLINE, False, route, width=2)
            for previous in targets[:index]:
                pygame.draw.circle(surface, TARGET, previous, 5)
            for upcoming in targets[index + 1:]:
                pygame.draw.circle(surface, MUTED, upcoming, 5, width=1)
        if self._scenario.stay_near_target:
            pygame.draw.circle(surface, OUTLINE, active, round(STATION_RADIUS * SCALE), width=2)

        final = index == len(targets) - 1
        radius = round((POINT_TOLERANCE if final else WAYPOINT_RADIUS) * SCALE)
        pygame.draw.circle(surface, TARGET, active, radius, width=2)
        if final:
            x, y = self._scenario.targets[index]
            angle = self._scenario.target_angle
            tip = _pixel(x + 0.48 * cos(angle), y + 0.48 * sin(angle))
            pygame.draw.line(surface, TARGET, active, tip, width=2)

    def draw(
        self,
        pose: NDArray[np.float64],
        rate: NDArray[np.float64],
        target_index: int,
        settle_fraction: float,
        outcome: str,
    ) -> NDArray[np.uint8] | None:
        if self.closed:
            return None
        surface = self._surface
        surface.blit(self._background, (0, 0))
        surface.set_clip(ARENA)
        self._draw_targets(target_index)
        x, y, angle = pose
        vx, vy = rate[:2]
        center = _pixel(x, y)
        velocity_tip = _pixel(x + 0.42 * vx, y + 0.42 * vy)
        heading_tip = _pixel(x + 0.37 * cos(angle), y + 0.37 * sin(angle))
        pygame.draw.line(surface, MUTED, center, velocity_tip, width=2)
        pygame.draw.circle(surface, MARKER, center, 10)
        pygame.draw.line(surface, MARKER, center, heading_tip, width=4)
        surface.set_clip(None)

        if outcome == "running":
            status, color = "In progress", TEXT
        else:
            status = OUTCOME_LABELS[outcome]
            color = TARGET if outcome == "success" else FAILURE
        surface.blit(self._font.render(status, True, color), (LEFT, ARENA.bottom + 17))
        target_count = len(self._target_pixels)
        if target_index < target_count - 1:
            progress = f"Waypoint {target_index + 1} / {target_count}"
        else:
            progress = f"Settled  {settle_fraction:.0%}"
        progress_text = self._font.render(progress, True, MUTED)
        surface.blit(progress_text, (ARENA.right - progress_text.get_width(), ARENA.bottom + 17))

        if self._screen is None:
            return pygame.surfarray.array3d(surface).transpose(1, 0, 2).copy()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                return None
        self._screen.blit(surface, (0, 0))
        pygame.display.flip()
        self._clock.tick(self._fps)
        return None

    def close(self) -> None:
        if self._screen is not None:
            pygame.display.quit()
            self._screen = None
        self.closed = True

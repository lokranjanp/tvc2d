from __future__ import annotations

from math import cos, degrees, hypot, sin
from random import Random

import numpy as np
from gymnasium.error import DependencyNotInstalled
from numpy.typing import NDArray

from .scenarios import (
    ARENA_HEIGHT,
    ARENA_WIDTH,
    DOCK_BODY_OFFSET,
    DOCK_BODY_RADIUS,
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
GROUND_DEPTH = 21
FLIGHT_VIEW = pygame.Rect(0, ARENA.top, ARENA.right + LEFT, ARENA.height + GROUND_DEPTH)
SIZE = (FLIGHT_VIEW.width, FLIGHT_VIEW.bottom + 72)

BACKGROUND = (10, 16, 28)
FLOOR = (9, 16, 31)
CORRIDOR = (43, 96, 133)
ALTITUDE_GUIDE = (23, 41, 61)
OUTLINE = (74, 107, 137)
TEXT = (234, 242, 250)
MUTED = (153, 174, 194)
TARGET = (100, 226, 203)
MARKER = (254, 191, 95)
FAILURE = (254, 145, 136)

OUTCOME_LABELS = {
    "success": "Complete",
    "timeout": "Time limit reached",
    "off_path": "Left the path corridor",
    "left_station": "Left the station-keeping zone",
    "out_of_bounds": "Left the flight sector",
    "station_contact": "Contact with station hull",
}


def _pixel(x: float, y: float) -> tuple[int, int]:
    return round(ARENA.left + x * SCALE), round(ARENA.bottom - y * SCALE)


def _star_positions() -> tuple[tuple[int, int, int], ...]:
    rng = Random(17)
    return tuple(
        (rng.randrange(ARENA.left, ARENA.right), rng.randrange(ARENA.top, ARENA.bottom), rng.randint(40, 120))
        for _ in range(105)
    )


STARS = _star_positions()


def paint_arena(surface: pygame.Surface, ruler_font: pygame.font.Font) -> None:
    old_clip = surface.get_clip()
    surface.set_clip(ARENA)
    surface.fill(FLOOR, ARENA)
    for band in range(56):
        strength = band * band / 55**2
        color = (9 + round(5 * strength), 16 + round(14 * strength), 31 + round(20 * strength))
        surface.fill(color, pygame.Rect(ARENA.left, ARENA.bottom - 56 + band, ARENA.width, 1))
    for x, y, light in STARS:
        pygame.draw.circle(surface, (light, light + 12, light + 22), (x, y), 1)

    levels = range(0, int(ARENA_HEIGHT), 2)
    for altitude in levels[1:]:
        _, y = _pixel(0, altitude)
        pygame.draw.line(surface, ALTITUDE_GUIDE, (ARENA.left, y), (ARENA.right, y))
    pygame.draw.rect(surface, OUTLINE, ARENA, width=1)
    surface.set_clip(old_clip)

    ground = pygame.Rect(ARENA.left, ARENA.bottom, ARENA.width, GROUND_DEPTH)
    surface.fill((24, 37, 51), ground)
    ridge = (7, 5, 9, 4, 5, 13, 6, 7, 14, 10, 4, 11, 7, 5, 11, 6)
    spacing = (ground.width - 1) / (len(ridge) - 1)
    terrain = [(ground.left + round(index * spacing), ground.top + y) for index, y in enumerate(ridge)]
    terrain += [(ground.right - 1, ground.bottom - 1), (ground.left, ground.bottom - 1)]
    pygame.draw.polygon(surface, (39, 54, 68), terrain)
    pygame.draw.line(surface, (87, 138, 161), ground.topleft, (ground.right - 1, ground.top))

    ruler_header = ruler_font.render("ALT", True, MUTED)
    surface.blit(ruler_header, ruler_header.get_rect(midright=(ARENA.left - 5, ARENA.top + 14)))
    for altitude in levels:
        _, y = _pixel(0, altitude)
        label = ruler_font.render(str(altitude), True, MUTED)
        surface.blit(label, label.get_rect(midright=(ARENA.left - 10, y)))
        pygame.draw.line(surface, OUTLINE, (ARENA.left - 6, y), (ARENA.left, y))


def _oriented_points(
    origin: tuple[int, int], angle: float, outline: tuple[tuple[int, int], ...]
) -> list[tuple[int, int]]:
    x, y = origin
    c, s = cos(angle), sin(angle)
    return [(round(x + fore * c - up * s), round(y - fore * s - up * c)) for fore, up in outline]


def paint_dock(surface: pygame.Surface, center: tuple[int, int], angle: float) -> None:
    offset = round(DOCK_BODY_OFFSET * SCALE)
    body = _oriented_points(center, angle, ((offset, 0),))[0]
    radius = round(DOCK_BODY_RADIUS * SCALE)
    mast = _oriented_points(center, angle, ((offset, 22), (offset, 48)))
    pygame.draw.line(surface, OUTLINE, *mast, width=2)
    panel = ((offset - 38, 46), (offset + 39, 46), (offset + 39, 53), (offset - 38, 53))
    points = _oriented_points(center, angle, panel)
    pygame.draw.polygon(surface, (34, 77, 114), points)
    pygame.draw.lines(surface, (74, 134, 163), True, points)
    for edge in (-1, 1):
        arm = _oriented_points(center, angle, ((4, edge * 14), (offset, edge * 12)))
        pygame.draw.line(surface, (68, 136, 146), *arm, width=2)
        pygame.draw.circle(surface, TARGET, arm[0], 3)
    pygame.draw.circle(surface, (28, 53, 71), body, radius)
    pygame.draw.circle(surface, OUTLINE, body, radius, width=2)
    sill = _oriented_points(center, angle, ((offset - 24, -9), (offset + 24, -9)))
    pygame.draw.line(surface, OUTLINE, *sill)
    windows = tuple((offset + x, 4) for x in (-15, -5, 5, 15))
    for window in _oriented_points(center, angle, windows):
        pygame.draw.circle(surface, (106, 174, 186), window, 3)


def paint_craft(surface: pygame.Surface, center: tuple[int, int], angle: float) -> None:
    tail = ((-21, -7), (-14, -5), (-14, 4), (-21, 7))
    tail_points = _oriented_points(center, angle, tail)
    pygame.draw.polygon(surface, (73, 106, 126), tail_points)
    pygame.draw.lines(surface, (121, 160, 177), True, tail_points)
    hull = ((-15, -8), (7, -8), (17, -4), (21, 0), (12, 7), (3, 11), (-9, 10), (-15, 4))
    hull_points = _oriented_points(center, angle, hull)
    pygame.draw.polygon(surface, (182, 204, 217), hull_points)
    pygame.draw.lines(surface, TEXT, True, hull_points, width=1)
    canopy = _oriented_points(center, angle, ((4, 8), (11, 5), (15, 2), (5, 2)))
    pygame.draw.polygon(surface, (34, 91, 123), canopy)
    for x in (-8, 5):
        gear = _oriented_points(center, angle, ((x, -7), (x - 3, -12), (x + 2, -12)))
        pygame.draw.lines(surface, (104, 151, 170), False, gear, width=2)
    light = _oriented_points(center, angle, ((19, 0),))[0]
    pygame.draw.circle(surface, MARKER, light, 2)


def paint_drive(surface: pygame.Surface, center: tuple[int, int], x: float, y: float) -> None:
    strength = hypot(x, y)
    if strength <= 0.05:
        return
    dx, dy = -x / strength, y / strength
    origin_x, origin_y = center
    end = 18 + 19 * min(1.0, strength)
    root = (round(origin_x + 11 * dx), round(origin_y + 11 * dy))
    tip = (round(origin_x + end * dx), round(origin_y + end * dy))
    pygame.draw.line(surface, (60, 135, 183), root, tip, width=4)
    pygame.draw.aaline(surface, (144, 225, 251), root, tip)


def pitch_degrees(angle: float) -> int:
    return round(degrees(angle)) % 360


class ArenaRenderer:
    def __init__(self, scenario: Scenario, mode: str, fps: int):
        self._scenario = scenario
        self._fps = fps
        self.closed = False
        self._screen: pygame.Surface | None = None
        if mode == "human":
            pygame.display.init()
            self._screen = pygame.display.set_mode(SIZE)
            pygame.display.set_caption("Planar Flight | Side view")
        pygame.font.init()
        self._clock = pygame.time.Clock()
        self._surface = pygame.Surface(SIZE)
        self._background = pygame.Surface(SIZE)
        self._corridor = pygame.Surface(SIZE, pygame.SRCALPHA)
        self._corridor_index = -1
        self._font = pygame.font.Font(None, 22)
        self._small_font = pygame.font.Font(None, 17)
        self._title_font = pygame.font.Font(None, 34)
        self._target_pixels = tuple(_pixel(*target) for target in scenario.targets)
        self._draw_background()

    def _draw_background(self) -> None:
        surface = self._background
        surface.fill(BACKGROUND)
        paint_arena(surface, self._small_font)
        surface.blit(self._title_font.render(self._scenario.title, True, TEXT), (LEFT, 23))
        controls = "Arrows  Accelerate    ·    Q/E  Pitch    ·    Space  Brake    ·    R  Restart    ·    Esc  Exit"
        surface.blit(self._font.render(controls, True, MUTED), (LEFT, FLIGHT_VIEW.bottom + 44))

    def _draw_targets(self, index: int) -> None:
        surface = self._surface
        targets = self._target_pixels
        active = targets[index]
        if self._scenario.is_route:
            route = (_pixel(*self._scenario.start[:2]), *targets)
            start = route[index]
            radius = round(TRACK_RADIUS * SCALE)
            if index != self._corridor_index:
                self._corridor.fill((0, 0, 0, 0))
                shade = (*CORRIDOR, 62)
                pygame.draw.line(self._corridor, shade, start, active, width=2 * radius)
                pygame.draw.circle(self._corridor, shade, start, radius)
                pygame.draw.circle(self._corridor, shade, active, radius)
                self._corridor_index = index
            surface.blit(self._corridor, (0, 0))
            pygame.draw.aalines(surface, OUTLINE, False, route)
            for previous in targets[:index]:
                pygame.draw.circle(surface, TARGET, previous, 5)
            for upcoming in targets[index + 1:]:
                pygame.draw.circle(surface, MUTED, upcoming, 5, width=1)
        if self._scenario.stay_near_target:
            pygame.draw.circle(surface, OUTLINE, active, round(STATION_RADIUS * SCALE), width=2)
        if self._scenario.has_dock:
            paint_dock(surface, active, self._scenario.target_angle)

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
        command: NDArray[np.float64],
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
        pygame.draw.aaline(surface, TARGET, center, velocity_tip)
        paint_drive(surface, center, *command[:2])
        paint_craft(surface, center, angle)
        surface.set_clip(None)

        target_x, target_y = self._scenario.targets[target_index]
        readings = (
            ("ALTITUDE", f"{y:.2f}"),
            ("SPEED", f"{hypot(vx, vy):.2f}"),
            ("PITCH", f"{pitch_degrees(angle):03d}°"),
            ("RANGE", f"{hypot(target_x - x, target_y - y):.2f}"),
        )
        for index, (label, value) in enumerate(readings):
            left = ARENA.right - 72 * (len(readings) - index)
            surface.blit(self._small_font.render(label, True, MUTED), (left, 13))
            surface.blit(self._font.render(value, True, TARGET), (left, 30))

        if outcome == "running":
            status, color = "In progress", TEXT
        else:
            status = OUTCOME_LABELS[outcome]
            color = TARGET if outcome == "success" else FAILURE
        surface.blit(self._font.render(status, True, color), (LEFT, FLIGHT_VIEW.bottom + 17))
        target_count = len(self._target_pixels)
        if target_index < target_count - 1:
            progress = f"Waypoint {target_index + 1} / {target_count}"
        else:
            progress = f"Settled  {settle_fraction:.0%}"
        progress_text = self._font.render(progress, True, MUTED)
        surface.blit(progress_text, (ARENA.right - progress_text.get_width(), FLIGHT_VIEW.bottom + 17))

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

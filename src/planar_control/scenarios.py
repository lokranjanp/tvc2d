from dataclasses import dataclass
from math import cos, isfinite, pi, sin

ARENA_WIDTH = 14.0
ARENA_HEIGHT = 9.0
TRACK_RADIUS = 1.25
WAYPOINT_RADIUS = 0.55
STATION_RADIUS = 1.15
DOCK_BODY_OFFSET = 1.85
DOCK_BODY_RADIUS = 0.65
POINT_TOLERANCE = 0.32
SPEED_TOLERANCE = 0.23
ANGLE_TOLERANCE = 0.15
SPIN_TOLERANCE = 0.25


def dock_body_center(port: tuple[float, float], heading: float) -> tuple[float, float]:
    x, y = port
    return x + DOCK_BODY_OFFSET * cos(heading), y + DOCK_BODY_OFFSET * sin(heading)


@dataclass(frozen=True)
class Scenario:
    title: str
    start: tuple[float, float, float]
    start_spin: float
    targets: tuple[tuple[float, float], ...]
    target_angle: float
    settle_steps: int
    max_steps: int
    stay_near_target: bool = False
    is_route: bool = False
    has_dock: bool = False

    def __post_init__(self) -> None:
        if not self.targets or (not self.is_route and len(self.targets) != 1):
            raise ValueError("Set one or more targets for a path, or one target for another template.")
        if len(self.start) != 3 or not all(isfinite(value) for value in self.start):
            raise ValueError("The start needs a finite position and heading.")
        if not isfinite(self.start_spin) or not isfinite(self.target_angle):
            raise ValueError("The heading and spin must be finite.")
        points = (self.start[:2], *self.targets)
        for point in points:
            if len(point) != 2 or not (0 <= point[0] <= ARENA_WIDTH and 0 <= point[1] <= ARENA_HEIGHT):
                raise ValueError("Keep the start and all targets inside the arena.")
        if self.is_route and any(start == end for start, end in zip(points, points[1:])):
            raise ValueError("Separate consecutive path points.")
        if self.settle_steps < 1 or self.max_steps < self.settle_steps:
            raise ValueError("The time limit must cover the settling period.")


SCENARIOS = {
    "follow_path": Scenario(
        title="Waypoint flight",
        start=(2.0, 1.6, 0.0),
        start_spin=0.0,
        targets=((2.0, 4.6), (4.8, 6.5), (8.5, 6.5), (11.6, 4.2)),
        target_angle=0.0,
        settle_steps=10,
        max_steps=480,
        is_route=True,
    ),
    "dock": Scenario(
        title="Station docking",
        start=(10.3, 6.7, 0.25 - pi),
        start_spin=0.0,
        targets=((4.0, 2.0),),
        target_angle=pi,
        settle_steps=12,
        max_steps=360,
        has_dock=True,
    ),
    "hover_turn": Scenario(
        title="Station keeping",
        start=(7.0, 4.5, 0.0),
        start_spin=0.0,
        targets=((7.0, 4.5),),
        target_angle=pi / 2,
        settle_steps=16,
        max_steps=240,
        stay_near_target=True,
    ),
    "stabilize": Scenario(
        title="Attitude recovery",
        start=(7.0, 4.5, 1.25),
        start_spin=1.1,
        targets=((7.0, 4.5),),
        target_angle=0.0,
        settle_steps=16,
        max_steps=200,
    ),
}

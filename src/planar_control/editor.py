from __future__ import annotations

from dataclasses import dataclass, replace
from math import atan2, ceil, cos, dist, sin

from .environment import FRAMES_PER_SECOND, RATE_SCALE, STEP_SECONDS, Info, Observation, PlanarControlEnv
from .policy import PlanarPolicy
from .rendering import (
    ARENA,
    BACKGROUND,
    CORRIDOR,
    FAILURE,
    FLIGHT_VIEW,
    LEFT,
    MARKER,
    MUTED,
    OUTCOME_LABELS,
    OUTLINE,
    SCALE,
    SIZE,
    TARGET,
    TEXT,
    _pixel,
    paint_arena,
    paint_craft,
    paint_dock,
    pygame,
)
from .scenarios import ARENA_HEIGHT, ARENA_WIDTH, SCENARIOS, STATION_RADIUS, Scenario

TEMPLATE_NAMES = {
    "follow_path": "Path",
    "dock": "Dock",
    "hover_turn": "Hover & turn",
    "stabilize": "Stabilize",
}
TABS = {
    name: pygame.Rect(LEFT + index * 112, 18, 104, 32)
    for index, name in enumerate(TEMPLATE_NAMES)
}
EDITOR_SIZE = (SIZE[0], FLIGHT_VIEW.bottom + 108)
RUN_BUTTON = pygame.Rect(LEFT, FLIGHT_VIEW.bottom + 57, 112, 32)
EDIT_BUTTON = RUN_BUTTON.move(120, 0)
RESET_BUTTON = pygame.Rect(LEFT + 120, FLIGHT_VIEW.bottom + 57, 132, 32)
LESS_SPIN = pygame.Rect(ARENA.right - 190, FLIGHT_VIEW.bottom + 57, 32, 32)
MORE_SPIN = LESS_SPIN.move(158, 0)
HANDLE_MARGIN = 0.9
HANDLE_RADIUS = 13


def _arena_point(pixel: tuple[int, int], *, inset: float = 0.0) -> tuple[float, float]:
    x = (pixel[0] - ARENA.left) / SCALE
    y = (ARENA.bottom - pixel[1]) / SCALE
    return (
        min(ARENA_WIDTH - inset, max(inset, x)),
        min(ARENA_HEIGHT - inset, max(inset, y)),
    )


def _heading_tip(pose: tuple[float, float, float], length: float) -> tuple[int, int]:
    x, y, angle = pose
    return _pixel(x + length * cos(angle), y + length * sin(angle))


@dataclass(frozen=True)
class Handle:
    kind: str
    pixel: tuple[int, int]
    index: int = 0


@dataclass
class Trial:
    env: PlanarControlEnv
    observation: Observation
    info: Info
    trail: list[tuple[int, int]]
    reward: float = 0.0

    def step(self, policy: PlanarPolicy) -> None:
        self.observation, reward, _, _, self.info = self.env.step(policy.act(self.observation))
        self.reward += reward
        # The first two observations encode arena position in [-1, 1].
        x = (float(self.observation[0]) + 1) * ARENA_WIDTH / 2
        y = (float(self.observation[1]) + 1) * ARENA_HEIGHT / 2
        center = _pixel(x, y)
        if self.trail[-1] != center:
            self.trail.append(center)


class ScenarioEditor:
    def __init__(self, template: str, policy: PlanarPolicy):
        self._template = template
        self._policy = policy
        self._setups = SCENARIOS.copy()
        self._drag: Handle | None = None
        self._trial: Trial | None = None
        self._warning: str | None = None

    @property
    def _setup(self) -> Scenario:
        return self._setups[self._template]

    @property
    def _paired_positions(self) -> bool:
        return self._template in ("hover_turn", "stabilize")

    def _handles(self) -> list[Handle]:
        setup = self._setup
        goal_pose = (*setup.targets[-1], setup.target_angle)
        handles = [
            Handle("start", _pixel(*setup.start[:2])),
            Handle("start_heading", _heading_tip(setup.start, 0.46)),
            Handle("goal_heading", _heading_tip(goal_pose, 0.84)),
        ]
        if not self._paired_positions:
            handles.extend(Handle("target", _pixel(*point), index) for index, point in enumerate(setup.targets))
        return handles

    def _change(self, **changes) -> None:
        try:
            self._setups[self._template] = replace(self._setup, **changes)
            self._warning = None
        except ValueError as error:
            self._warning = str(error)

    def _move_handle(self, pixel: tuple[int, int]) -> None:
        handle = self._drag
        if handle is None:
            return
        setup = self._setup
        if handle.kind == "start":
            point = _arena_point(pixel, inset=HANDLE_MARGIN)
            start = (*point, setup.start[2])
            if self._paired_positions:
                self._change(start=start, targets=(point,))
            else:
                self._change(start=start)
        elif handle.kind == "target":
            targets = list(setup.targets)
            targets[handle.index] = _arena_point(pixel, inset=HANDLE_MARGIN)
            self._change(targets=tuple(targets))
        elif handle.kind in ("start_heading", "goal_heading"):
            start_heading = handle.kind == "start_heading"
            origin = _pixel(*(setup.start[:2] if start_heading else setup.targets[-1]))
            if dist(pixel, origin) < 4:
                return
            angle = atan2(origin[1] - pixel[1], pixel[0] - origin[0])
            if start_heading:
                self._change(start=(*setup.start[:2], angle))
            else:
                self._change(target_angle=angle)

    def _remove_waypoint(self, pixel: tuple[int, int]) -> None:
        setup = self._setup
        if self._trial is not None or not setup.is_route:
            return
        nearest = min(range(len(setup.targets)), key=lambda index: dist(pixel, _pixel(*setup.targets[index])))
        if dist(pixel, _pixel(*setup.targets[nearest])) > HANDLE_RADIUS:
            return
        if len(setup.targets) == 1:
            self._warning = "Keep a goal for the path. Drag it to change its position."
            return
        self._drag = None
        self._change(targets=setup.targets[:nearest] + setup.targets[nearest + 1:])

    def _stop_trial(self) -> None:
        if self._trial is not None:
            self._trial.env.close()
            self._trial = None

    def _run_trial(self) -> None:
        self._stop_trial()
        self._drag = None
        self._warning = None
        setup = self._setup
        if setup.is_route:
            points = (setup.start[:2], *setup.targets)
            length = sum(dist(start, end) for start, end in zip(points, points[1:]))
            steps = ceil((length + 0.5 * len(setup.targets)) / STEP_SECONDS)
            setup = replace(setup, max_steps=max(setup.max_steps, steps))
        env = PlanarControlEnv(self._template, render_mode="rgb_array", configuration=setup)
        observation, info = env.reset(options={"randomize": False})
        self._trial = Trial(env, observation, info, [_pixel(*setup.start[:2])])

    def _click(self, pixel: tuple[int, int]) -> None:
        self._drag = None
        for name, tab in TABS.items():
            if tab.collidepoint(pixel):
                self._stop_trial()
                self._template = name
                self._warning = None
                return
        if RUN_BUTTON.collidepoint(pixel):
            self._run_trial()
            return
        if self._trial is not None:
            if EDIT_BUTTON.collidepoint(pixel):
                self._stop_trial()
            return
        if RESET_BUTTON.collidepoint(pixel):
            self._setups[self._template] = SCENARIOS[self._template]
            self._warning = None
        elif self._template == "stabilize" and (LESS_SPIN.collidepoint(pixel) or MORE_SPIN.collidepoint(pixel)):
            delta = -0.25 if LESS_SPIN.collidepoint(pixel) else 0.25
            limit = float(RATE_SCALE[2])
            self._change(start_spin=max(-limit, min(limit, self._setup.start_spin + delta)))
        elif ARENA.collidepoint(pixel):
            nearest = min(self._handles(), key=lambda handle: dist(pixel, handle.pixel))
            if dist(pixel, nearest.pixel) <= HANDLE_RADIUS:
                self._drag = nearest
            elif self._setup.is_route:
                point = _arena_point(pixel, inset=HANDLE_MARGIN)
                self._change(targets=(*self._setup.targets, point))

    def _label(self, text: str, pixel: tuple[int, int], color=TEXT) -> None:
        self._screen.blit(self._font.render(text, True, color), pixel)

    def _button(self, rect: pygame.Rect, label: str, *, active: bool = False) -> None:
        hover = rect.collidepoint(pygame.mouse.get_pos())
        pygame.draw.rect(self._screen, CORRIDOR if active or hover else BACKGROUND, rect, border_radius=6)
        color = TARGET if active else OUTLINE
        pygame.draw.rect(self._screen, color, rect, width=1, border_radius=6)
        text = self._font.render(label, True, TEXT)
        self._screen.blit(text, text.get_rect(center=rect.center))

    def _draw_setup(self) -> None:
        setup = self._setup
        screen = self._screen
        paint_arena(screen, self._ruler_font)
        screen.set_clip(ARENA)
        start = _pixel(*setup.start[:2])
        targets = [_pixel(*point) for point in setup.targets]
        goal = targets[-1]
        if setup.is_route:
            pygame.draw.lines(screen, OUTLINE, False, [start, *targets], width=2)
        if setup.has_dock:
            paint_dock(screen, goal, setup.target_angle)
        if setup.stay_near_target:
            pygame.draw.circle(screen, OUTLINE, goal, round(STATION_RADIUS * SCALE), width=2)
        for index, point in enumerate(targets[:-1], start=1):
            pygame.draw.circle(screen, TARGET, point, 6)
            self._label(str(index), (point[0] + 8, point[1] - 18), TARGET)

        start_tip = _heading_tip(setup.start, 0.46)
        goal_tip = _heading_tip((*setup.targets[-1], setup.target_angle), 0.84)
        pygame.draw.line(screen, TARGET, goal, goal_tip, width=2)
        pygame.draw.line(screen, MARKER, start, start_tip, width=2)
        pygame.draw.circle(screen, TARGET, goal, 15, width=2)
        paint_craft(screen, start, setup.start[2])
        pygame.draw.circle(screen, MARKER, start, 4)
        pygame.draw.circle(screen, MARKER, start_tip, 5)
        pygame.draw.circle(screen, TARGET, goal_tip, 5)
        screen.set_clip(None)

    def _draw(self) -> None:
        screen = self._screen
        screen.fill(BACKGROUND)
        for name, tab in TABS.items():
            self._button(tab, TEMPLATE_NAMES[name], active=self._template == name)
        trial = self._trial
        if trial is None:
            self._label("Edit flight plan", (ARENA.right - 112, 27), MUTED)
        else:
            info = trial.info
            readout = f"ALT {info['altitude']:.2f}   VY {info['vertical_speed']:+.2f}   RNG {info['distance']:.2f}"
            text = self._font.render(readout, True, TARGET)
            screen.blit(text, (ARENA.right - text.get_width(), 27))
        if trial is None:
            self._draw_setup()
            help_text = "Drag markers and pitch handles."
            if self._setup.is_route:
                help_text = "Drag to move   ·   Click to append   ·   Right-click a waypoint to remove it"
            legend = "Amber start   ·   Teal goal   ·   Small dots set pitch"
            self._label(self._warning or legend, (LEFT, FLIGHT_VIEW.bottom + 10), FAILURE if self._warning else TEXT)
            self._label(help_text, (LEFT, FLIGHT_VIEW.bottom + 32), MUTED)
            self._button(RUN_BUTTON, "Run policy", active=True)
            self._button(RESET_BUTTON, "Reset template")
            if self._template == "stabilize":
                self._button(LESS_SPIN, "−")
                self._label(f"Spin {self._setup.start_spin:+.2f} rad/s", (LESS_SPIN.right + 8, LESS_SPIN.y + 8), MUTED)
                self._button(MORE_SPIN, "+")
        else:
            frame = trial.env.render()
            view = frame[FLIGHT_VIEW.top:FLIGHT_VIEW.bottom, FLIGHT_VIEW.left:FLIGHT_VIEW.right]
            pygame.surfarray.blit_array(self._view_surface, view.transpose(1, 0, 2))
            screen.blit(self._view_surface, FLIGHT_VIEW.topleft)
            if len(trial.trail) > 2:
                screen.set_clip(ARENA)
                pygame.draw.lines(screen, MARKER, False, trial.trail[:-1])
                screen.set_clip(None)
            outcome = trial.info["outcome"]
            status = OUTCOME_LABELS.get(outcome, "In progress")
            elapsed = trial.info["elapsed_steps"] * STEP_SECONDS
            color = TEXT if outcome == "running" else TARGET if outcome == "success" else FAILURE
            self._label(status, (LEFT, FLIGHT_VIEW.bottom + 10), color)
            reached = trial.info["waypoints_reached"]
            metrics = f"{elapsed:.2f}s   ·   Reward {trial.reward:.2f}   ·   Targets {reached}/{len(self._setup.targets)}"
            self._label(metrics, (LEFT, FLIGHT_VIEW.bottom + 32), MUTED)
            self._button(RUN_BUTTON, "Replay", active=True)
            self._button(EDIT_BUTTON, "Edit setup")
        pygame.display.flip()

    def run(self) -> None:
        pygame.display.init()
        try:
            self._screen = pygame.display.set_mode(EDITOR_SIZE)
            pygame.display.set_caption("Planar Flight | Side-view planner")
            pygame.font.init()
            self._font = pygame.font.Font(None, 21)
            self._ruler_font = pygame.font.Font(None, 17)
            self._view_surface = pygame.Surface(FLIGHT_VIEW.size)
            clock = pygame.time.Clock()
            while True:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        return
                    if event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_ESCAPE:
                            return
                        if event.key == pygame.K_RETURN:
                            self._run_trial()
                    elif event.type == pygame.MOUSEBUTTONDOWN:
                        if event.button == 1:
                            self._click(event.pos)
                        elif event.button == 3:
                            self._remove_waypoint(event.pos)
                    elif event.type == pygame.MOUSEMOTION and self._drag:
                        self._move_handle(event.pos)
                    elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                        self._drag = None
                if self._trial is not None and self._trial.info["outcome"] == "running":
                    self._trial.step(self._policy)
                self._draw()
                clock.tick(FRAMES_PER_SECOND)
        finally:
            self._stop_trial()
            pygame.display.quit()

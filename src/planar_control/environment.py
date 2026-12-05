from __future__ import annotations

from math import atan2, cos, sin
from typing import TYPE_CHECKING, Any

import gymnasium as gym
import numpy as np
from gymnasium.error import ResetNeeded
from numpy.typing import NDArray

from .scenarios import (
    ANGLE_TOLERANCE,
    ARENA_HEIGHT,
    ARENA_WIDTH,
    POINT_TOLERANCE,
    SCENARIOS,
    SPEED_TOLERANCE,
    SPIN_TOLERANCE,
    STATION_RADIUS,
    TRACK_RADIUS,
    WAYPOINT_RADIUS,
    Scenario,
)

if TYPE_CHECKING:
    from .rendering import ArenaRenderer

Observation = NDArray[np.float32]
Info = dict[str, Any]

FRAMES_PER_SECOND = 20
STEP_SECONDS = 1 / FRAMES_PER_SECOND
ARENA_SIZE = np.array([ARENA_WIDTH, ARENA_HEIGHT])
DAMPING = np.array([1.5, 1.5, 2.4])
DRIVE_GAIN = np.array([3.8, 3.8, 8.0])
RATE_SCALE = DRIVE_GAIN / DAMPING
DECAY = np.exp(-DAMPING * STEP_SECONDS)
DECAY_INTEGRAL = -np.expm1(-DAMPING * STEP_SECONDS) / DAMPING


class PlanarControlEnv(gym.Env[Observation, NDArray[np.float32]]):
    """Control the translation and rotation of a marker in a fictional arena."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": FRAMES_PER_SECOND}

    def __init__(
        self,
        scenario: str = "stabilize",
        render_mode: str | None = None,
        *,
        configuration: Scenario | None = None,
    ):
        super().__init__()
        if scenario not in SCENARIOS:
            raise ValueError(f"Unknown scenario {scenario!r}. Choose from {', '.join(SCENARIOS)}.")
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"Unknown render mode {render_mode!r}.")

        self.scenario = scenario
        self.render_mode = render_mode
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-1.0, 1.0, shape=(13,), dtype=np.float32)
        self._scenario = SCENARIOS[scenario] if configuration is None else configuration
        self._targets = np.asarray(self._scenario.targets, dtype=np.float64)
        self._route_points = np.vstack((self._scenario.start[:2], self._targets))
        self._renderer: ArenaRenderer | None = None
        self._outcome = "uninitialized"

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Observation, Info]:
        super().reset(seed=seed)
        self._pose = np.array(self._scenario.start)
        self._rate = np.array([0.0, 0.0, self._scenario.start_spin])
        if (options or {}).get("randomize", True):
            self._pose += self.np_random.uniform(-1, 1, size=3) * [0.18, 0.18, 0.15]
            self._rate += self.np_random.uniform(-1, 1, size=3) * [0.16, 0.16, 0.22]

        self._steps = 0
        self._target_index = 0
        self._settled_steps = 0
        self._outcome = "running"
        if self.render_mode == "human":
            self.render()
        return self._observation(), self._info()

    def step(
        self, action: NDArray[np.float32]
    ) -> tuple[Observation, float, bool, bool, Info]:
        if self._outcome != "running":
            raise ResetNeeded("Call reset() before starting a new episode.")

        action = np.asarray(action, dtype=np.float64)
        if action.shape != (3,) or not np.isfinite(action).all():
            raise ValueError("Expected three finite action values (horizontal, vertical, rotation).")
        action = np.clip(action, -1.0, 1.0)
        previous_distance = self._distance
        previous_angle_error = abs(self._angle_error)
        final_target = self._target_index == len(self._targets) - 1

        # Exact integration over an interval with a constant command and linear damping.
        steady_rate = RATE_SCALE * action
        rate_difference = self._rate - steady_rate
        self._pose += steady_rate * STEP_SECONDS + rate_difference * DECAY_INTEGRAL
        self._rate = steady_rate + rate_difference * DECAY
        self._pose[2] = atan2(sin(self._pose[2]), cos(self._pose[2]))
        self._steps += 1

        distance = self._distance
        angle_error = abs(self._angle_error)
        reward = 2.0 * (previous_distance - distance) - 0.01 * distance
        if final_target:
            reward += 0.4 * (previous_angle_error - angle_error) - 0.005 * angle_error
        reward -= 0.005 + 0.005 * float(np.mean(action**2))

        failure = self._failure(distance)
        if failure is not None:
            self._outcome = failure
            reward -= 10.0
        elif final_target:
            self._settled_steps = self._settled_steps + 1 if self._is_settled(distance) else 0
            if self._settled_steps >= self._scenario.settle_steps:
                self._outcome = "success"
                reward += 10.0
        elif distance <= WAYPOINT_RADIUS:
            self._target_index += 1
            reward += 2.0

        terminated = self._outcome != "running"
        truncated = not terminated and self._steps >= self._scenario.max_steps
        if truncated:
            self._outcome = "timeout"
        if self.render_mode == "human":
            self.render()
        return self._observation(), float(reward), terminated, truncated, self._info()

    @property
    def _distance(self) -> float:
        return float(np.linalg.norm(self._targets[self._target_index] - self._pose[:2]))

    @property
    def _angle_error(self) -> float:
        difference = self._scenario.target_angle - self._pose[2]
        return atan2(sin(difference), cos(difference))

    @property
    def _settle_fraction(self) -> float:
        return self._settled_steps / self._scenario.settle_steps

    def _failure(self, distance: float) -> str | None:
        position = self._pose[:2]
        if np.any(position < 0.0) or np.any(position > ARENA_SIZE):
            return "out_of_bounds"
        if self._scenario.is_route:
            start = self._route_points[self._target_index]
            end = self._targets[self._target_index]
            segment = end - start
            projection = np.clip(np.dot(position - start, segment) / np.dot(segment, segment), 0, 1)
            if np.linalg.norm(position - (start + projection * segment)) > TRACK_RADIUS:
                return "off_path"
        if self._scenario.stay_near_target and distance > STATION_RADIUS:
            return "left_station"
        return None

    def _is_settled(self, distance: float) -> bool:
        return (
            distance <= POINT_TOLERANCE
            and np.linalg.norm(self._rate[:2]) <= SPEED_TOLERANCE
            and abs(self._angle_error) <= ANGLE_TOLERANCE
            and abs(self._rate[2]) <= SPIN_TOLERANCE
        )

    def _observation(self) -> Observation:
        x, y = 2.0 * self._pose[:2] / ARENA_SIZE - 1.0
        vx, vy, spin = self._rate / RATE_SCALE
        dx, dy = (self._targets[self._target_index] - self._pose[:2]) / ARENA_SIZE
        heading = self._pose[2]
        error = self._angle_error
        observation = np.array(
            [
                x, y, vx, vy, sin(heading), cos(heading), spin,
                dx, dy, sin(error), cos(error),
                self._target_index / len(self._targets), self._settle_fraction,
            ],
            dtype=np.float32,
        )
        return np.clip(observation, -1.0, 1.0, out=observation)

    def _info(self) -> Info:
        success = self._outcome == "success"
        return {
            "scenario": self.scenario,
            "outcome": self._outcome,
            "is_success": success,
            "waypoints_reached": self._target_index + int(success),
            "target": tuple(float(coordinate) for coordinate in self._targets[self._target_index]),
            "distance": self._distance,
            "angle_error": self._angle_error,
            "settle_fraction": self._settle_fraction,
            "elapsed_steps": self._steps,
        }

    @property
    def window_closed(self) -> bool:
        return self._renderer is not None and self._renderer.closed

    def render(self) -> NDArray[np.uint8] | None:
        if self.render_mode is None:
            return None
        if self._outcome == "uninitialized":
            raise ResetNeeded("Call reset() before rendering the environment.")
        if self._renderer is None:
            from .rendering import ArenaRenderer

            self._renderer = ArenaRenderer(self._scenario, self.render_mode, FRAMES_PER_SECOND)
        return self._renderer.draw(
            self._pose, self._rate, self._target_index, self._settle_fraction, self._outcome
        )

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()

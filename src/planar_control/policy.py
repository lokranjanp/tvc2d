from __future__ import annotations

import json
from math import atan2, tanh
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .scenarios import ARENA_HEIGHT, ARENA_WIDTH

POLICY_FORMAT = "planar-control-inertial-v2"
WEIGHT_COUNT = 4


class PlanarPolicy:
    """Shared translation and rotation weights for all four scenarios."""

    def __init__(self, weights: ArrayLike):
        values = np.asarray(weights, dtype=np.float64)
        if values.shape != (WEIGHT_COUNT,) or not np.isfinite(values).all():
            raise ValueError(f"Expected {WEIGHT_COUNT} finite policy weights.")
        (
            self._position_weight,
            self._velocity_weight,
            self._heading_weight,
            self._spin_weight,
        ) = (float(value) for value in values)

    def act(self, observation: NDArray[np.float32]) -> NDArray[np.float32]:
        vx, vy = map(float, observation[2:4])
        dx, dy = map(float, observation[7:9])
        spin = float(observation[6])
        heading_error = atan2(observation[9], observation[10])
        return np.array(
            [
                tanh(self._position_weight * dx * ARENA_WIDTH + self._velocity_weight * vx),
                tanh(self._position_weight * dy * ARENA_HEIGHT + self._velocity_weight * vy),
                tanh(self._heading_weight * heading_error + self._spin_weight * spin),
            ],
            dtype=np.float32,
        )

    def save(self, path: Path) -> None:
        payload = {
            "format": POLICY_FORMAT,
            "weights": [
                self._position_weight,
                self._velocity_weight,
                self._heading_weight,
                self._spin_weight,
            ],
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
            temporary_path = Path(temporary.name)
        try:
            temporary_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: Path) -> PlanarPolicy:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("format") != POLICY_FORMAT:
            raise ValueError(f"Expected a {POLICY_FORMAT} checkpoint.")
        try:
            return cls(payload.get("weights"))
        except (TypeError, ValueError) as error:
            raise ValueError("Invalid policy weights in checkpoint.") from error

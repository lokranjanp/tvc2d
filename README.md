# Planar Control 2D

Train an agent to move and orient a fictional platform in a 2D test arena. Each episode uses one scenario. The platform has independent controls for horizontal motion, vertical motion, and rotation. The arena and drive coefficients use arbitrary units.

## Run the preview

Use Python 3.10 or newer. From the project directory, run the following commands in your project environment.

```sh
python -m pip install -e '.[preview]'
python -m planar_control follow_path --seed 7
```

Use the arrow keys to move, **Q** and **E** to rotate, **R** to restart, and **Esc** to exit. The amber marker shows the platform and its heading. The gray line from the marker shows its velocity. The teal ring shows the active target.

## Watch the trained policy

```sh
python -m planar_control follow_path --policy models/planar_policy.json --seed 7
```

Replace `follow_path` with `dock`, `hover_turn`, or `stabilize` to watch the same policy in another scenario. The window holds the final frame, and the terminal reports the outcome, reward, and simulated time. Press **R** for another start or **Esc** to exit.

## Build a test scenario on screen

```sh
python -m planar_control follow_path --edit
```

Choose a template from the tabs. Drag the amber start and teal goal to position them, and drag the small colored dots to set their headings. The editor uses the bundled policy by default. Pass `--policy PATH` to use another checkpoint.

- **Path** lets you drag any waypoint, click an empty spot to append a waypoint and make it the new goal, or right-click a waypoint to remove it.
- **Dock** lets you move the start and dock independently and set the desired docking heading.
- **Hover & turn** lets you move the station and set both the initial and desired headings.
- **Stabilize** lets you choose the recovery location, initial and desired headings, and initial spin.

Select **Run policy** to start at the exact edited pose. The amber trail shows the policy's actual motion. The preview reports the outcome, elapsed time, reward, and targets reached. **Replay** repeats the current setup, **Edit setup** returns to the editor, and **Reset template** restores the preset. Edits are kept per tab for the current editor session. Custom setups use the same task checks as the presets, so sharper turns and unusual start conditions can expose failures.

## Scenarios

- `stabilize` starts the platform tilted and spinning. Recover its heading and hold still near the center for 0.8 simulated seconds.
- `follow_path` starts near the bottom of the arena. Follow the shaded corridor through the waypoints in order, then stop and align at the final waypoint for 0.5 seconds.
- `dock` starts away from the docking marker. Approach it, slow down, and hold the required position and heading for 0.6 seconds.
- `hover_turn` requires a 90° counterclockwise turn while keeping the platform inside the station circle. Hold the new heading and settle for 0.8 seconds.

At a final target, the settling timer runs while the platform stays within 0.32 arena units of the target, its speed stays at or below 0.23 units per second, its heading error stays within 0.15 radians, and its angular speed stays within 0.25 radians per second. Missing any tolerance resets the timer.

## Use it for training

Install with `python -m pip install -e .` for headless training. The included trainer uses cross-entropy policy search. It samples candidate weights, runs each candidate in all four scenarios, and updates the sampling distribution from the candidates with the highest mean episode reward. One policy learns four weights from these rollouts and uses the active target in the observation to run any scenario.

```sh
python -m planar_control.train train --seed 7 --output models/planar_policy.json
python -m planar_control.train evaluate models/planar_policy.json --episodes 32
```

The bundled checkpoint completed all 32 held-out starts in each scenario. Mean simulated completion times were 8.30 seconds for the path, 4.41 for docking, 2.37 for the station turn, and 2.41 for stabilization. The evaluation command reports success, mean reward, and mean episode time per scenario.

Pass `PlanarControlEnv` to your Gymnasium-compatible trainer or use the following loop to sample an episode.

```python
from planar_control import PlanarControlEnv

env = PlanarControlEnv(scenario="stabilize")
observation, info = env.reset(seed=7)
env.action_space.seed(7)

while True:
    action = env.action_space.sample()  # Replace with your policy's action.
    observation, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        print(info["outcome"], info["is_success"])
        break

env.close()
```

`reset(seed=...)` reproduces the starting position, heading, and velocities for a given scenario. Pass `options={"randomize": False}` for the nominal start. Episode completion or leaving the arena, route corridor, or station circle sets `terminated`. Reaching the scenario's step limit sets `truncated`. The `info` dict includes the outcome, target coordinates, number of targets reached, distance to the current target, and fraction of the required settling interval completed.

For video or visual inspection, install the preview extra and use `render_mode="rgb_array"` or `render_mode="human"`. The RGB mode returns a `uint8` image in height, width, channel order. Human mode draws at 20 frames per second.

### Actions and dynamics

The action vector has three values in `[-1, 1]`, ordered as horizontal drive, vertical drive, and rotation. Positive commands move right, move up, and turn counterclockwise. Finite out-of-range values are clipped. Each action advances a fixed 0.05 simulated seconds. The environment integrates each axis exactly over that interval with constant drive and linear damping, so motion carries over between actions and gradually decays when the drive is released.

### Observation and reward

The observation has 13 `float32` values in `[-1, 1]`, in the following order.

1. Horizontal and vertical position, normalized across the arena.
2. Horizontal and vertical velocity, each scaled by the corresponding full-drive steady-state speed.
3. Sine and cosine of the platform heading.
4. Angular velocity, scaled by the full-drive steady-state angular speed.
5. Horizontal and vertical offset to the active target, divided by the arena width and height.
6. Sine and cosine of the signed heading error, measured from the current heading to the target heading.
7. Active target index divided by the number of targets, using a zero-based index.
8. Fraction of the required settling interval completed.

Rewards favor closing distance to the active target and reducing heading error at the final target. Each step also carries small penalties for distance, elapsed time, and drive effort. Intermediate waypoints award `+2`, successful completion awards `+10`, and leaving a permitted region incurs `-10`.

# Planar Flight

Pilot a small fictional spacecraft through a 2D flight sector, or train an agent to fly it. The craft has independent slide and rotation controls. Releasing the controls lets the craft coast at its current velocity and spin. The sector and drive coefficients use arbitrary units.

## Run the preview

Use Python 3.10 or newer. From the project directory, run the following commands in your project environment.

```sh
python -m pip install -e '.[preview]'
python -m planar_control dock --seed 7
```

The preview shows the spacecraft in profile. Left and right are horizontal travel, and up and down change altitude relative to the zero line at the surface. The altitude scale is on the left. Use the arrow keys to accelerate and **Q** or **E** to pitch. Apply opposite input to slow down or hold **Space** to brake both drift and spin. Press **R** to restart and **Esc** to exit. The HUD shows altitude, speed, pitch, and range to the active target. Pitch is measured from the horizontal, with 0° pointing right and 90° pointing up. The thin teal vector shows velocity, and the short blue trail shows a slide command.

## Watch the trained policy

```sh
python -m planar_control follow_path --policy models/planar_policy.json --seed 7
```

Replace `follow_path` with `dock`, `hover_turn`, or `stabilize` to watch the same policy in another scenario. The window holds the final frame, and the terminal reports the outcome, reward, and simulated time. Press **R** for another start or **Esc** to exit.

## Build a test scenario on screen

```sh
python -m planar_control follow_path --edit
```

Choose a template from the tabs. Drag the amber start and teal goal to place them in the side view, and drag the small colored dots to set their pitch. The editor uses the bundled policy by default. Pass `--policy PATH` to use another checkpoint.

- **Path** lets you drag any waypoint, click an empty spot to append a waypoint and make it the new goal, or right-click a waypoint to remove it.
- **Dock** lets you move the start and dock independently and set the desired docking heading.
- **Hover & turn** lets you move the station and set both the initial and desired headings.
- **Stabilize** lets you choose the recovery location, initial and desired headings, and initial spin.

Select **Run policy** to start at the exact edited pose. The amber trail shows the policy's actual motion. The preview reports the outcome, elapsed time, reward, and targets reached. **Replay** repeats the current setup, **Edit setup** returns to the editor, and **Reset template** restores the preset. Edits are kept per tab for the current editor session. Custom setups use the same task checks as the presets, so sharper turns and unusual start conditions can expose failures.

## Scenarios

- `stabilize` starts the platform tilted and spinning. Recover its heading and hold still near the center for 0.8 simulated seconds.
- `follow_path` starts near the bottom of the arena. Follow the shaded corridor through the waypoints in order, then stop and align at the final waypoint for 0.5 seconds.
- `dock` starts away from the station. Approach its highlighted port, match its heading, and settle for 0.6 seconds. Contact with the station's round hull ends the run.
- `hover_turn` requires a 90° counterclockwise turn while keeping the platform inside the station circle. Hold the new heading and settle for 0.8 seconds.

At a final target, the settling timer runs while the platform stays within 0.32 arena units of the target, its speed stays at or below 0.23 units per second, its heading error stays within 0.15 radians, and its angular speed stays within 0.25 radians per second. Missing any tolerance resets the timer.

## Use it for training

Install with `python -m pip install -e .` for headless training. The trainer uses cross-entropy policy search. It samples candidate weights, runs each candidate in all four scenarios, and updates the sampling distribution from the candidates with the highest mean episode reward. It selects the saved policy by success rate on an additional set of starts. One policy uses the active target in the observation to fly any of the four scenarios.

```sh
python -m planar_control.train train --seed 7 --output models/planar_policy.json
python -m planar_control.train evaluate models/planar_policy.json --episodes 32
```

The bundled inertial-flight checkpoint completed all 32 held-out starts in each scenario. Mean simulated completion times were 12.06 seconds for the path, 7.90 for docking, 7.56 for station keeping, and 7.48 for attitude recovery. The evaluation command reports success, mean reward, and mean episode time per scenario.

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

`reset(seed=...)` reproduces the starting position, heading, and velocities for a given scenario. Pass `options={"randomize": False}` for the nominal start. Episode completion, station contact, or leaving the flight sector, route corridor, or station-keeping zone sets `terminated`. Reaching the scenario's step limit sets `truncated`. The `info` dict includes the outcome, target coordinates, number of targets reached, speed, altitude, vertical speed, heading, range to the current target, and fraction of the required settling interval completed.

For video or visual inspection, install the preview extra and use `render_mode="rgb_array"` or `render_mode="human"`. The RGB mode returns a `uint8` image in height, width, channel order. Human mode draws at 20 frames per second.

### Actions and dynamics

The action vector has three values in `[-1, 1]`, ordered as horizontal drive, vertical drive, and rotation. Positive commands accelerate right, up, and counterclockwise. Finite out-of-range values are clipped. Each action advances a fixed 0.05 simulated seconds at constant acceleration. A zero command preserves the current rates, so the craft continues to drift and turn.

### Observation and reward

The observation has 13 `float32` values in `[-1, 1]`, in the following order.

1. Horizontal and vertical position, normalized across the arena.
2. Horizontal and vertical velocity, each normalized as `rate / (scale + abs(rate))`.
3. Sine and cosine of the platform heading.
4. Angular velocity, normalized by the same formula with its own scale.
5. Horizontal and vertical offset to the active target, divided by the arena width and height.
6. Sine and cosine of the signed heading error, measured from the current heading to the target heading.
7. Active target index divided by the number of targets, using a zero-based index.
8. Fraction of the required settling interval completed.

Rewards favor closing distance to the active target and reducing heading error at the final target. Each step also carries small penalties for distance, elapsed time, and drive effort. Intermediate waypoints award `+2`, successful completion awards `+10`, and station contact or leaving a permitted region incurs `-10`.

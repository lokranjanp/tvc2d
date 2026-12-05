import argparse
from pathlib import Path

import numpy as np
from gymnasium.error import DependencyNotInstalled

from .environment import STEP_SECONDS, PlanarControlEnv
from .policy import PlanarPolicy
from .scenarios import SCENARIOS


def main() -> None:
    parser = argparse.ArgumentParser(description="Play a scenario or watch a trained policy.")
    parser.add_argument("scenario", nargs="?", choices=SCENARIOS, default="stabilize")
    parser.add_argument("--seed", type=int, help="Seed for the sequence of starting states.")
    parser.add_argument("--policy", type=Path, help="Play back this trained policy checkpoint.")
    args = parser.parse_args()

    try:
        policy = PlanarPolicy.load(args.policy) if args.policy else None
    except (OSError, ValueError) as error:
        parser.error(str(error))

    env = PlanarControlEnv(args.scenario, render_mode="human")
    try:
        observation, _ = env.reset(seed=args.seed)
        import pygame

        if policy is not None:
            pygame.display.set_caption("Planar Control | Trained policy")
            print("Trained policy active. Press R for another run or Esc to exit.", flush=True)
        else:
            print("Arrow keys move, Q/E rotate, R restarts, and Esc exits.", flush=True)

        finished = False
        total_reward = 0.0
        restart_held = False
        while not env.window_closed:
            keys = pygame.key.get_pressed()
            if keys[pygame.K_ESCAPE]:
                break
            restart_pressed = keys[pygame.K_r]
            if restart_pressed and not restart_held:
                observation, _ = env.reset()
                finished = False
                total_reward = 0.0
            restart_held = restart_pressed
            if finished:
                env.render()
                continue

            if policy is None:
                action = np.array(
                    [
                        keys[pygame.K_RIGHT] - keys[pygame.K_LEFT],
                        keys[pygame.K_UP] - keys[pygame.K_DOWN],
                        keys[pygame.K_q] - keys[pygame.K_e],
                    ],
                    dtype=np.float32,
                )
            else:
                action = policy.act(observation)
            observation, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            finished = terminated or truncated
            if finished:
                elapsed = info["elapsed_steps"] * STEP_SECONDS
                print(f"{info['outcome']}  reward {total_reward:.2f}  time {elapsed:.2f}s", flush=True)
    except DependencyNotInstalled as error:
        parser.exit(2, f"{error}\n")
    finally:
        env.close()


if __name__ == "__main__":
    main()

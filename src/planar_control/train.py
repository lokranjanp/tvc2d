from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .environment import STEP_SECONDS, PlanarControlEnv
from .policy import WEIGHT_COUNT, PlanarPolicy
from .scenarios import SCENARIOS

HELD_OUT_SEED = 2**32
SELECTION_SEEDS = range(2**33, 2**33 + 12)


@dataclass(frozen=True)
class Episode:
    reward: float
    success: bool
    steps: int


def rollout(env: PlanarControlEnv, policy: PlanarPolicy, seed: int) -> Episode:
    observation, _ = env.reset(seed=seed)
    total_reward = 0.0
    finished = False
    while not finished:
        observation, reward, terminated, truncated, info = env.step(policy.act(observation))
        total_reward += reward
        finished = terminated or truncated
    return Episode(total_reward, info["is_success"], info["elapsed_steps"])


def train(
    environments: list[PlanarControlEnv], generations: int, population: int, seed: int
) -> PlanarPolicy:
    rng = np.random.default_rng(seed)
    mean = np.zeros(WEIGHT_COUNT)
    spread = np.full(WEIGHT_COUNT, 1.25)
    elite_count = max(2, population // 4)
    best_policy = PlanarPolicy(mean)
    best_score = (-1, -np.inf)
    total_steps = 0

    for generation in range(generations):
        candidates = rng.normal(mean, spread, size=(population, WEIGHT_COUNT))
        candidates[0] = mean
        # Use the same starting states for every candidate in this generation.
        seeds = [int(value) for value in rng.integers(0, HELD_OUT_SEED, size=len(environments))]
        scores = []
        successes = []
        for candidate in candidates:
            policy = PlanarPolicy(candidate)
            episodes = [rollout(env, policy, seed) for env, seed in zip(environments, seeds)]
            scores.append(sum(episode.reward for episode in episodes) / len(episodes))
            successes.append(sum(episode.success for episode in episodes))
            total_steps += sum(episode.steps for episode in episodes)

        elite_indices = np.argsort(scores)[-elite_count:]
        winner = int(elite_indices[-1])
        finalist = PlanarPolicy(candidates[winner])
        selection_runs = [
            rollout(env, finalist, selection_seed)
            for env in environments
            for selection_seed in SELECTION_SEEDS
        ]
        selection_score = (
            sum(episode.success for episode in selection_runs),
            sum(episode.reward for episode in selection_runs) / len(selection_runs),
        )
        total_steps += sum(episode.steps for episode in selection_runs)
        if selection_score > best_score:
            best_policy = finalist
            best_score = selection_score
        elite = candidates[elite_indices]
        mean = elite.mean(axis=0)
        spread = np.maximum(elite.std(axis=0), 0.15)
        print(
            f"Generation {generation + 1:02d}/{generations}  "
            f"reward {scores[winner]:6.2f}  "
            f"success {successes[winner]}/{len(environments)}  "
            f"selection {selection_score[0]}/{len(selection_runs)}  "
            f"total steps {total_steps:,}",
            flush=True,
        )

    return best_policy


def evaluate(
    environments: list[PlanarControlEnv], policy: PlanarPolicy, episodes: int, seed: int
) -> None:
    print(f"Evaluation on {episodes} starts per scenario beginning at seed {seed}")
    for env in environments:
        results = [rollout(env, policy, seed + index) for index in range(episodes)]
        successes = sum(result.success for result in results)
        mean_reward = sum(result.reward for result in results) / episodes
        mean_time = sum(result.steps for result in results) * STEP_SECONDS / episodes
        print(
            f"{env.scenario:<12}  success {successes:>3}/{episodes}  "
            f"mean reward {mean_reward:>6.2f}  mean time {mean_time:>5.2f}s"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train or evaluate a Planar Control policy.")
    commands = parser.add_subparsers(dest="command", required=True)

    training = commands.add_parser("train", help="Learn one policy from all four scenarios.")
    training.add_argument("--output", type=Path, default=Path("models/planar_policy.json"))
    training.add_argument("--seed", type=int, default=7)
    training.add_argument("--generations", type=int, default=18)
    training.add_argument("--population", type=int, default=20)
    training.add_argument("--eval-episodes", type=int, default=32)

    evaluation = commands.add_parser("evaluate", help="Measure success, reward, and episode time.")
    evaluation.add_argument("checkpoint", type=Path)
    evaluation.add_argument("--episodes", type=int, default=32)
    evaluation.add_argument("--seed", type=int, default=HELD_OUT_SEED)

    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    if args.command == "train":
        if args.generations < 1 or args.population < 4 or args.eval_episodes < 1:
            parser.error("Use at least one generation, four candidates, and one evaluation episode.")
    elif args.episodes < 1:
        parser.error("--episodes must be at least one")

    environments = [PlanarControlEnv(scenario) for scenario in SCENARIOS]
    try:
        if args.command == "train":
            policy = train(environments, args.generations, args.population, args.seed)
            policy.save(args.output)
            print(f"Saved {args.output}")
            evaluate(environments, policy, args.eval_episodes, HELD_OUT_SEED)
        else:
            evaluate(environments, PlanarPolicy.load(args.checkpoint), args.episodes, args.seed)
    except (OSError, ValueError) as error:
        parser.exit(2, f"{error}\n")
    finally:
        for env in environments:
            env.close()


if __name__ == "__main__":
    main()

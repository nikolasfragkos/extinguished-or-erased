"""Reproduce Brown and Young's single-goal PPO training as a sanity check.

This script is not part of the experiment. It trains PPO on the upstream maze with one
goal and, every ``--eval-every`` steps, measures success rate, mean episode length and
path ratio on a separate evaluation environment. Each evaluation row also records the
mean return and length of the latest training episodes, the quantity plotted in the
upstream training curves. Results are recorded in docs/notebook.md.

Usage:
    .venv/bin/python scripts/baseline_upstream.py --goal red_square --seed 0 --save-obs
"""

import argparse
import csv
import os
import random
import time
from collections import deque
from pathlib import Path
from typing import Any

os.environ["SDL_VIDEODRIVER"] = "dummy"

import matplotlib.image
import numpy as np
import torch
from gymnasium.wrappers import TimeLimit
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv

from relapse.upstream.maze_env import MazeEnv

# Upstream single-goal setting
MAZE_SIZE = 8
AGENT = "grey_circle"
MAX_EPISODE_STEPS = 200
N_ENVS = 4

DEFAULT_GOAL = "red_ring"
DEFAULT_IMAGE_SIZE = 64
# Upstream's from-scratch budget per single-goal agent
DEFAULT_STEPS = 3_010_000
DEFAULT_EVAL_EVERY = 50_000

# Brown and Young's hyperparameters, as listed in docs/design.md, section "Agent"
PPO_KWARGS: dict[str, Any] = {
    "learning_rate": 1e-4,
    "n_steps": 256,
    "batch_size": 64,
    "n_epochs": 10,
    "gamma": 0.95,
    "gae_lambda": 0.9,
    "clip_range": 0.2,
    "ent_coef": 0.01,
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
}

EVAL_EPISODES = 100
EVAL_SEED_OFFSET = 10_000
OBS_PNG_SCALE = 6

CSV_FIELDS = [
    "steps",
    "wall_clock_s",
    "train_steps_per_s",
    "success_rate",
    "mean_length",
    "path_ratio",
    "rollout_return",
    "rollout_length",
]


def make_maze(goal: str, image_size: int) -> TimeLimit:
    """Build the upstream maze with one goal, image observations and a 200-step limit.

    The time limit is the innermost wrapper, as with upstream's ``gym.make``, so the
    Monitor that SB3 adds outside it also records episodes that time out.
    """
    env = MazeEnv(
        size=MAZE_SIZE,
        observation_mode="image",
        target_image_size=image_size,
        goals=[goal],
        agent=AGENT,
    )
    return TimeLimit(env, max_episode_steps=MAX_EPISODE_STEPS)


def shortest_path_length(
    obstacles: np.ndarray, start: np.ndarray, goal: np.ndarray
) -> int:
    """Return the fewest up/right/down/left moves from start to goal, found by BFS.

    Cells where ``obstacles`` is True cannot be entered. Raises ValueError if the goal
    cannot be reached.
    """
    size_rows, size_cols = obstacles.shape
    start_cell = (int(start[0]), int(start[1]))
    goal_cell = (int(goal[0]), int(goal[1]))
    distance = {start_cell: 0}
    queue = deque([start_cell])
    while queue:
        row, col = queue.popleft()
        if (row, col) == goal_cell:
            return distance[(row, col)]
        for d_row, d_col in ((-1, 0), (0, 1), (1, 0), (0, -1)):
            nxt = (row + d_row, col + d_col)
            if (
                0 <= nxt[0] < size_rows
                and 0 <= nxt[1] < size_cols
                and not obstacles[nxt]
                and nxt not in distance
            ):
                distance[nxt] = distance[(row, col)] + 1
                queue.append(nxt)
    raise ValueError(f"Goal {goal_cell} is unreachable from {start_cell}")


def goal_position(env: MazeEnv) -> np.ndarray:
    """Return the grid position of the maze's only goal."""
    goals = [
        obj for name, obj in env.maze.objects.items() if name.startswith("goal_")
    ]
    if len(goals) != 1:
        raise ValueError(f"Expected one goal, found {len(goals)}")
    return goals[0].pos


def save_observations(
    observations: np.ndarray, out_dir: Path, scale: int = OBS_PNG_SCALE
) -> list[Path]:
    """Save each channels-first uint8 image as a PNG, enlarged by nearest neighbour.

    Every pixel becomes a ``scale`` x ``scale`` block of the same colour, so the file
    shows the observation's exact values. Files are named obs_env<i>.png.
    """
    paths: list[Path] = []
    for i, observation in enumerate(observations):
        image = np.transpose(observation, (1, 2, 0))
        image = np.repeat(np.repeat(image, scale, axis=0), scale, axis=1)
        path = out_dir / f"obs_env{i}.png"
        matplotlib.image.imsave(path, image)
        paths.append(path)
    return paths


def evaluate(model: PPO, env: TimeLimit, episodes: int) -> dict[str, float]:
    """Run sampled-action episodes and return success rate, mean length and path ratio.

    Episode i is reset with seed EVAL_SEED_OFFSET + i. The torch, NumPy and Python
    random states are saved first and restored afterwards, so evaluation leaves
    training unchanged. Path ratio is averaged over successful episodes only and is
    NaN if none succeeds.
    """
    torch_state = torch.get_rng_state()
    numpy_state = np.random.get_state()
    python_state = random.getstate()
    try:
        successes = 0
        lengths: list[int] = []
        ratios: list[float] = []
        for i in range(episodes):
            obs, _ = env.reset(seed=EVAL_SEED_OFFSET + i)
            maze_env: MazeEnv = env.unwrapped
            shortest = shortest_path_length(
                maze_env.maze.obstacles,
                maze_env.maze.objects["agent"].pos,
                goal_position(maze_env),
            )
            steps = 0
            terminated = truncated = False
            while not (terminated or truncated):
                action, _ = model.predict(obs, deterministic=False)
                obs, _, terminated, truncated, _ = env.step(int(action))
                steps += 1
            lengths.append(steps)
            if terminated:
                successes += 1
                ratios.append(steps / shortest)
        return {
            "success_rate": successes / episodes,
            "mean_length": float(np.mean(lengths)),
            "path_ratio": float(np.mean(ratios)) if ratios else float("nan"),
        }
    finally:
        torch.set_rng_state(torch_state)
        np.random.set_state(numpy_state)
        random.setstate(python_state)


def format_value(value: float, digits: int) -> str:
    """Format a number for the CSV, writing NaN as an empty field."""
    return "" if np.isnan(value) else f"{value:.{digits}f}"


class BaselineEvalCallback(BaseCallback):
    """Evaluate every ``eval_every`` steps, print one line and append a row to a CSV.

    If ``save_obs_dir`` is set, the observations from the training VecEnv's first
    reset are saved there as PNGs when training starts.
    """

    def __init__(
        self,
        eval_env: TimeLimit,
        eval_every: int,
        csv_path: Path,
        save_obs_dir: Path | None = None,
    ) -> None:
        super().__init__()
        self.eval_env = eval_env
        self.eval_every = eval_every
        self.csv_path = csv_path
        self.save_obs_dir = save_obs_dir
        self.start_time = 0.0
        self.eval_seconds = 0.0

    def _on_training_start(self) -> None:
        self.start_time = time.perf_counter()
        with self.csv_path.open("w", newline="") as f:
            csv.writer(f).writerow(CSV_FIELDS)
        if self.save_obs_dir is not None:
            # learn() has just reset the VecEnv, so _last_obs is the first policy input
            paths = save_observations(self.model._last_obs, self.save_obs_dir)
            print(f"Saved {len(paths)} observations to {self.save_obs_dir}", flush=True)

    def _on_step(self) -> bool:
        # The step count grows by N_ENVS per call, so it hits each multiple exactly
        if self.num_timesteps % self.eval_every == 0:
            self._evaluate()
        return True

    def _rollout_stats(self) -> tuple[float, float]:
        """Mean return and length of the latest (up to 100) training episodes."""
        episodes = self.model.ep_info_buffer
        if not episodes:
            return float("nan"), float("nan")
        returns = [episode["r"] for episode in episodes]
        lengths = [episode["l"] for episode in episodes]
        return float(np.mean(returns)), float(np.mean(lengths))

    def _evaluate(self) -> None:
        eval_start = time.perf_counter()
        metrics = evaluate(self.model, self.eval_env, EVAL_EPISODES)
        now = time.perf_counter()
        train_seconds = (eval_start - self.start_time) - self.eval_seconds
        self.eval_seconds += now - eval_start
        wall_clock = now - self.start_time
        steps_per_s = self.num_timesteps / train_seconds
        rollout_return, rollout_length = self._rollout_stats()

        with self.csv_path.open("a", newline="") as f:
            csv.writer(f).writerow(
                [
                    self.num_timesteps,
                    f"{wall_clock:.1f}",
                    f"{steps_per_s:.1f}",
                    f"{metrics['success_rate']:.3f}",
                    f"{metrics['mean_length']:.2f}",
                    format_value(metrics["path_ratio"], 3),
                    format_value(rollout_return, 3),
                    format_value(rollout_length, 2),
                ]
            )
        print(
            f"steps {self.num_timesteps:>9,d} | {wall_clock:7.1f} s"
            f" | {steps_per_s:6.1f} steps/s | success {metrics['success_rate']:.2f}"
            f" | length {metrics['mean_length']:6.1f}"
            f" | path ratio {metrics['path_ratio']:5.2f}"
            f" | rollout return {rollout_return:+6.2f}",
            flush=True,
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse and check the command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--goal", default=DEFAULT_GOAL, help="e.g. red_ring, red_square"
    )
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=2, help="torch CPU threads")
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--eval-every", type=int, default=DEFAULT_EVAL_EVERY)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="output folder (default: runs/baseline/<goal>_<image-size>/seed<seed>)",
    )
    parser.add_argument(
        "--save-obs",
        action="store_true",
        help="save the first training observations as PNGs in the output folder",
    )
    args = parser.parse_args(argv)
    if args.image_size <= 0 or args.image_size % MAZE_SIZE != 0:
        parser.error(f"--image-size must be a positive multiple of {MAZE_SIZE}")
    if args.steps <= 0:
        parser.error("--steps must be positive")
    if args.eval_every <= 0 or args.eval_every % N_ENVS != 0:
        parser.error(f"--eval-every must be a positive multiple of {N_ENVS}")
    if args.out_dir is None:
        args.out_dir = (
            Path("runs")
            / "baseline"
            / f"{args.goal}_{args.image_size}"
            / f"seed{args.seed}"
        )
    return args


def main(argv: list[str] | None = None) -> None:
    """Train, evaluate periodically and save the final model."""
    args = parse_args(argv)
    torch.set_num_threads(args.threads)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    maze_kwargs = {"goal": args.goal, "image_size": args.image_size}

    train_env = make_vec_env(
        make_maze,
        n_envs=N_ENVS,
        seed=args.seed,
        vec_env_cls=DummyVecEnv,
        env_kwargs=maze_kwargs,
    )
    model = PPO(
        "CnnPolicy", train_env, device="cpu", seed=args.seed, verbose=0, **PPO_KWARGS
    )
    n_params = sum(p.numel() for p in model.policy.parameters())
    print(f"Policy parameters: {n_params:,}", flush=True)

    eval_env = make_maze(**maze_kwargs)
    callback = BaselineEvalCallback(
        eval_env,
        args.eval_every,
        args.out_dir / "eval.csv",
        save_obs_dir=args.out_dir if args.save_obs else None,
    )
    model.learn(total_timesteps=args.steps, callback=callback)

    model_path = args.out_dir / "model.zip"
    model.save(model_path)
    print(f"Saved {model_path} after {model.num_timesteps:,} steps", flush=True)
    train_env.close()
    eval_env.close()


if __name__ == "__main__":
    main()

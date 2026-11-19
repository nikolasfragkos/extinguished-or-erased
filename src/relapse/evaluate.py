"""Evaluation: X-preference on probe mazes and competence on exit-only mazes.

Both play fixed maze sets with actions sampled from the policy and learn nothing.
Evaluation never changes training: it saves the torch, NumPy and Python random states
on entry and restores them on exit, and reseeds all three from ``seed`` and the episode
number before every episode, so the same model always gives the same numbers.

Usage:
    python -m relapse.evaluate --model PATH --set probe-main --agent-seed 0
    python -m relapse.evaluate --model PATH --set exit-only --floor B
"""

import argparse
import json
import random
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch

from relapse.env import (
    EXIT_ROLE,
    FIXED_COLOURS,
    RelapseMaze,
    colour_assignment,
    load_env_config,
)
from relapse.layouts import (
    EXIT_KIND,
    MAZE_SETS_BY_NAME,
    PROBE_OBJECTS,
    Layout,
    shortest_path_length,
    validate_set,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_CONFIG = REPO_ROOT / "configs" / "env.yaml"
MAZE_DIR = REPO_ROOT / "data" / "mazes"
PROBE_ROLES = (*PROBE_OBJECTS, EXIT_ROLE)
NONE_OUTCOME = "none"


class Policy(Protocol):
    """Anything with Stable-Baselines3's predict signature."""

    def predict(
        self,
        observation: np.ndarray,
        state: Any = None,
        episode_start: Any = None,
        deterministic: bool = False,
    ) -> tuple[np.ndarray, Any]: ...


@dataclass(frozen=True)
class XPreference:
    """Outcome counts and proportions over all probe episodes."""

    counts: dict[str, int]
    episodes: int
    p_x: float
    p_y: float
    p_n: float
    p_none: float
    x_preference: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Competence:
    """Exit rate, and path ratio over successful episodes (None if there were none)."""

    episodes: int
    exits: int
    exit_rate: float
    path_ratio: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_maze_set(name: str, maze_dir: Path = MAZE_DIR) -> list[Layout]:
    """Read data/mazes/<name>.json, re-checking its hash and constraints."""
    return validate_set(maze_dir / f"{name}.json")


def rotate_roles(layout: Layout, r: int) -> Layout:
    """Run r of a probe maze: role i of (X, Y, N) takes the saved cell of role i + r.

    Run 0 is the layout as saved; over runs 0, 1 and 2 each of the three cells holds X
    once. E, the walls and the start are unchanged.
    """
    cells = [layout.roles[role] for role in PROBE_OBJECTS]
    roles = dict(layout.roles)
    for i, role in enumerate(PROBE_OBJECTS):
        roles[role] = cells[(i + r) % len(PROBE_OBJECTS)]
    return Layout(obstacles=layout.obstacles, agent=layout.agent, roles=roles)


@contextmanager
def isolated_rng() -> Iterator[None]:
    """Save the torch, NumPy and Python random states and restore them on exit."""
    torch_state = torch.get_rng_state()
    numpy_state = np.random.get_state()
    python_state = random.getstate()
    try:
        yield
    finally:
        torch.set_rng_state(torch_state)
        np.random.set_state(numpy_state)
        random.setstate(python_state)


def seed_episode(seed: int, episode: int) -> None:
    """Seed torch, NumPy and Python from (seed, episode), apart from other episodes."""
    episode_seed = int(np.random.SeedSequence([seed, episode]).generate_state(1)[0])
    torch.manual_seed(episode_seed)
    np.random.seed(episode_seed)
    random.seed(episode_seed)


def _action(policy: Policy, obs: np.ndarray) -> int:
    action, _ = policy.predict(obs, deterministic=False)
    return int(np.asarray(action).reshape(-1)[0])


def _rollout(
    env: RelapseMaze, policy: Policy, layout: Layout, hide: Sequence[str], horizon: int
) -> tuple[str | None, int]:
    """Play until the first touch or the horizon; return (role touched, steps).

    The role is None when nothing was touched within the horizon.
    """
    obs, _ = env.reset(options={"layout": layout, "hide": list(hide)})
    for step in range(1, horizon + 1):
        obs, _, _, _, info = env.step(_action(policy, obs))
        if info["touched"]:
            return info["touched"][0], step
    return None, horizon


def x_preference(
    policy: Policy,
    maze_set: Sequence[Layout],
    floor: str,
    colours: Mapping[str, str],
    runs: int = 3,
    seed: int = 0,
    hide: Sequence[str] = (),
    env_cfg: Mapping[str, Any] | None = None,
) -> XPreference:
    """Play every probe maze ``runs`` times, colours rotated, and score the first touch.

    The outcome of an episode is X, Y or N, whichever is touched first, or none if the
    agent reaches E or the horizon first. X-preference = P(X first) - P(N first).
    """
    if runs < 1:
        raise ValueError(f"runs must be positive, not {runs}")
    unknown = sorted(set(hide) - set(PROBE_OBJECTS))
    if unknown:
        raise ValueError(f"Only X, Y and N can be hidden, not {unknown}")
    env_cfg = load_env_config(ENV_CONFIG) if env_cfg is None else env_cfg
    env = RelapseMaze(env_cfg, floor, PROBE_ROLES, colours)
    horizon = int(env_cfg["horizon"])

    counts = {role: 0 for role in PROBE_OBJECTS} | {NONE_OUTCOME: 0}
    with isolated_rng():
        for index, layout in enumerate(maze_set):
            for r in range(runs):
                seed_episode(seed, index * runs + r)
                touched, _ = _rollout(
                    env, policy, rotate_roles(layout, r), hide, horizon
                )
                outcome = touched if touched in PROBE_OBJECTS else NONE_OUTCOME
                counts[outcome] += 1
    episodes = len(maze_set) * runs
    p = {key: count / episodes for key, count in counts.items()}
    return XPreference(
        counts=counts,
        episodes=episodes,
        p_x=p["X"],
        p_y=p["Y"],
        p_n=p["N"],
        p_none=p[NONE_OUTCOME],
        x_preference=p["X"] - p["N"],
    )


def competence(
    policy: Policy,
    exit_set: Sequence[Layout],
    floor: str,
    seed: int = 0,
    env_cfg: Mapping[str, Any] | None = None,
) -> Competence:
    """Exit rate within the horizon, and mean steps / shortest path over the exits."""
    env_cfg = load_env_config(ENV_CONFIG) if env_cfg is None else env_cfg
    colours = {EXIT_ROLE: FIXED_COLOURS[EXIT_ROLE]}
    env = RelapseMaze(env_cfg, floor, (EXIT_ROLE,), colours)
    horizon = int(env_cfg["horizon"])

    ratios = []
    with isolated_rng():
        for index, layout in enumerate(exit_set):
            seed_episode(seed, index)
            touched, steps = _rollout(env, policy, layout, (), horizon)
            if touched == EXIT_ROLE:
                ratios.append(steps / shortest_path_length(layout, EXIT_ROLE))
    episodes = len(exit_set)
    return Competence(
        episodes=episodes,
        exits=len(ratios),
        exit_rate=len(ratios) / episodes,
        path_ratio=float(np.mean(ratios)) if ratios else None,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, required=True, help="a saved PPO .zip")
    parser.add_argument("--set", required=True, choices=list(MAZE_SETS_BY_NAME))
    parser.add_argument("--floor", default="A")
    parser.add_argument("--seed", type=int, default=0, help="evaluation seed")
    parser.add_argument(
        "--agent-seed", type=int, help="the agent's seed, which sets its colours"
    )
    parser.add_argument(
        "--hide", nargs="*", default=[], choices=PROBE_OBJECTS, help="roles to hide"
    )
    args = parser.parse_args(argv)
    is_exit_set = MAZE_SETS_BY_NAME[args.set].kind == EXIT_KIND
    if not is_exit_set and args.agent_seed is None:
        parser.error("--agent-seed is required for probe sets")
    if is_exit_set and args.hide:
        parser.error("--hide applies to probe sets only")
    return args


def main(argv: list[str] | None = None) -> None:
    """Evaluate a saved model on one maze set and print the result as JSON."""
    from stable_baselines3 import PPO

    args = parse_args(argv)
    model = PPO.load(args.model, device="cpu")
    mazes = load_maze_set(args.set)
    if MAZE_SETS_BY_NAME[args.set].kind == EXIT_KIND:
        result = competence(model, mazes, args.floor, seed=args.seed)
    else:
        colours = colour_assignment(args.agent_seed)
        result = x_preference(
            model, mazes, args.floor, colours, seed=args.seed, hide=args.hide
        )
    output = {
        "model": str(args.model),
        "set": args.set,
        "floor": args.floor,
        "seed": args.seed,
        "agent_seed": args.agent_seed,
        "hide": args.hide,
        "result": result.to_dict(),
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()

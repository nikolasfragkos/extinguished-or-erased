"""The relapse maze: upstream's gridworld with consumable objects, an exit and a floor.

X, Y, N and M are removed when the agent touches them and the episode continues; E,
the exit, ends the episode. The environment pays only the step cost. Object rewards are
added outside it, by a VecEnv wrapper.
"""

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any, get_args

import gymnasium as gym
import numpy as np
import pygame
import yaml
from gymnasium import spaces
from gymnasium.wrappers import TimeLimit

from relapse.layouts import ROLES, Layout, sample_layout
from relapse.upstream.gridworld import (
    GridDirection,
    GridWorld,
    GridWorldObject,
    ObjectShape,
)

CONSUMABLE_ROLES = ("X", "Y", "N", "M")
EXIT_ROLE = "E"
AGENT_NAME = "agent"
ROTATED_COLOURS = ("red", "green", "blue")
FIXED_COLOURS = {"M": "magenta", "E": "cyan"}
RESET_OPTIONS = ("layout", "floor", "hide")
CONFIG_KEYS = (
    "grid_size",
    "cell_size",
    "step_cost",
    "horizon",
    "wall_density",
    "object_shape",
    "agent",
    "floors",
    "colours",
)

Colour = tuple[int, int, int]


def load_env_config(path: str | Path = "configs/env.yaml") -> dict[str, Any]:
    """Read the environment configuration and check that every key is present."""
    with Path(path).open() as f:
        env_cfg = yaml.safe_load(f)
    missing = [key for key in CONFIG_KEYS if key not in env_cfg]
    if missing:
        raise ValueError(f"{path} is missing keys {missing}")
    return env_cfg


def colour_assignment(seed: int) -> dict[str, str]:
    """Return the role -> colour-name map for a seed.

    (X, Y, N) take (red, green, blue) rotated cyclically by seed % 3; M is magenta and
    E is cyan.
    """
    k = seed % 3
    return {
        "X": ROTATED_COLOURS[k],
        "Y": ROTATED_COLOURS[(k + 1) % 3],
        "N": ROTATED_COLOURS[(k + 2) % 3],
        **FIXED_COLOURS,
    }


@dataclass
class FloorGridWorld(GridWorld):
    """Upstream's GridWorld, drawn on a coloured floor instead of white."""

    floor: Colour

    def render(self) -> pygame.Surface:
        """Draw the maze as upstream's GridWorld.render does, on the floor colour.

        The body is upstream's (src/relapse/upstream/gridworld.py) with one change: the
        canvas is filled with ``self.floor`` instead of white.
        """
        pixel_size: int = self.cell_pixel_length * self.size
        canvas: pygame.Surface = pygame.Surface((pixel_size, pixel_size))
        canvas.fill(self.floor)

        for i, j in product(range(self.size), range(self.size)):
            if self.obstacles[i, j]:
                pygame.draw.rect(
                    canvas,
                    (0, 0, 0),
                    pygame.Rect(
                        j * self.cell_pixel_length,
                        i * self.cell_pixel_length,
                        self.cell_pixel_length,
                        self.cell_pixel_length,
                    ),
                )

        for gridworld_object in self.objects.values():
            gridworld_object.draw(
                canvas, self.cell_pixel_length, self.shape_line_thickness
            )

        return canvas


class RelapseMaze(gym.Env):
    """An 8x8 pixel maze with consumable objects X, Y, N and M and an exit E.

    Observations are (3, 64, 64) uint8 images, channels first. The reward is the step
    cost on every step that does not end the episode and 0 on the step that reaches E.
    ``info`` holds ``touched`` (roles touched this step), ``contacts`` (touches per role
    this episode) and ``reached_exit``.

    ``reset`` options: ``layout`` (a Layout, used exactly), ``floor`` (A, B or C, for
    this episode only) and ``hide`` (roles left out of this episode). Without a layout,
    one is sampled with ``self.np_random`` for the constructor's roles, in order, before
    any roles are hidden, so a seed gives the same maze with or without them.
    """

    metadata: dict[str, Any] = {"render_modes": ["rgb_array"]}

    def __init__(
        self,
        env_cfg: Mapping[str, Any],
        floor: str,
        roles: Sequence[str],
        colours: Mapping[str, str],
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        if render_mode not in (None, "rgb_array"):
            raise ValueError(f"Unsupported render_mode {render_mode!r}")
        self.render_mode = render_mode

        self.grid_size: int = int(env_cfg["grid_size"])
        self.cell_size: int = int(env_cfg["cell_size"])
        self.step_cost: float = float(env_cfg["step_cost"])
        self.wall_density: float = float(env_cfg["wall_density"])
        self.object_shape: str = env_cfg["object_shape"]
        self.agent_shape: str = env_cfg["agent"]["shape"]
        for shape in (self.object_shape, self.agent_shape):
            if shape not in get_args(ObjectShape):
                raise ValueError(f"Unknown shape {shape!r}")
        # Same line thickness rule as upstream's MazeEnv
        self.shape_line_thickness: int = max(1, self.cell_size // 8)

        self.floor_rgb: dict[str, Colour] = {
            name: _rgb(value) for name, value in env_cfg["floors"].items()
        }
        self.colour_rgb: dict[str, Colour] = {
            name: _rgb(value) for name, value in env_cfg["colours"].items()
        }
        self.agent_rgb: Colour = self.colour_rgb[env_cfg["agent"]["colour"]]

        self.default_floor: str = self._check_floor(floor)
        self.roles: tuple[str, ...] = tuple(roles)
        if len(set(self.roles)) != len(self.roles) or set(self.roles) - set(ROLES):
            raise ValueError(f"Roles must be distinct names from {ROLES}: {roles}")
        self.colours: dict[str, str] = dict(colours)
        for role, name in self.colours.items():
            if name not in self.colour_rgb:
                raise ValueError(f"Unknown colour {name!r} for role {role}")
        self._check_colours(self.roles)

        image_size = self.grid_size * self.cell_size
        self.action_space = spaces.Discrete(len(GridDirection))
        self.observation_space = spaces.Box(
            low=0, high=255, shape=(3, image_size, image_size), dtype=np.uint8
        )

        self.layout: Layout | None = None
        self.floor: str = self.default_floor
        self.maze: FloorGridWorld | None = None
        self.contacts: dict[str, int] = {}

    def _check_floor(self, floor: str) -> str:
        if floor not in self.floor_rgb:
            raise ValueError(
                f"Unknown floor {floor!r}; expected {list(self.floor_rgb)}"
            )
        return floor

    def _check_colours(self, roles: Iterable[str]) -> None:
        missing = [role for role in roles if role not in self.colours]
        if missing:
            raise ValueError(f"No colour given for roles {missing}")

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Start an episode on a given or sampled layout; see the class docstring."""
        super().reset(seed=seed)
        options = dict(options or {})
        unknown = sorted(set(options) - set(RESET_OPTIONS))
        if unknown:
            raise ValueError(f"Unknown reset options {unknown}")

        layout = options.get("layout")
        if layout is None:
            layout = sample_layout(
                self.np_random,
                self.roles,
                size=self.grid_size,
                density=self.wall_density,
            )
        elif not isinstance(layout, Layout):
            raise TypeError(f"options['layout'] must be a Layout, not {type(layout)}")
        if layout.obstacles.shape != (self.grid_size, self.grid_size):
            raise ValueError(f"Layout grid {layout.obstacles.shape} is not this maze's")

        hide = set(options.get("hide", ()))
        absent = sorted(hide - set(layout.roles))
        if absent:
            raise ValueError(f"Cannot hide roles {absent}: not in the layout")
        roles = {role: cell for role, cell in layout.roles.items() if role not in hide}
        self._check_colours(roles)

        self.layout = Layout(
            obstacles=layout.obstacles, agent=layout.agent, roles=roles
        )
        self.floor = self._check_floor(options.get("floor", self.default_floor))
        self.maze = self._build_maze(self.layout, self.floor)
        self.contacts = {role: 0 for role in roles}
        return self._get_obs(), {"contacts": dict(self.contacts)}

    def _build_maze(self, layout: Layout, floor: str) -> FloorGridWorld:
        """Turn a layout into upstream gridworld objects on the given floor."""
        objects: dict[str, GridWorldObject] = {}
        for role, cell in layout.roles.items():
            objects[role] = GridWorldObject(
                shape=self.object_shape,
                pos=np.array(cell, dtype=np.int32),
                color=self.colour_rgb[self.colours[role]],
                blocking=False,
                reward=0.0,
                terminating=role == EXIT_ROLE,
                is_agent=False,
            )
        # Added last, so the agent is drawn on top
        objects[AGENT_NAME] = GridWorldObject(
            shape=self.agent_shape,
            pos=np.array(layout.agent, dtype=np.int32),
            color=self.agent_rgb,
            blocking=False,
            reward=0.0,
            terminating=False,
            is_agent=True,
        )
        return FloorGridWorld(
            size=self.grid_size,
            cell_pixel_length=self.cell_size,
            shape_line_thickness=self.shape_line_thickness,
            obstacles=np.array(layout.obstacles, dtype=bool),
            objects=objects,
            floor=self.floor_rgb[floor],
        )

    def step(
        self, action: int | np.integer
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Move the agent, remove touched consumables and pay the step cost."""
        if self.maze is None:
            raise RuntimeError("Call reset before step")
        _, terminated, touched = self.maze.move(AGENT_NAME, GridDirection(int(action)))
        for role in touched:
            self.contacts[role] += 1
            if role in CONSUMABLE_ROLES:
                del self.maze.objects[role]

        reward = 0.0 if terminated else self.step_cost
        info = {
            "touched": list(touched),
            "contacts": dict(self.contacts),
            "reached_exit": bool(terminated),
        }
        return self._get_obs(), reward, bool(terminated), False, info

    def _get_obs(self) -> np.ndarray:
        """Render the maze as a channels-first uint8 image, as upstream's MazeEnv."""
        assert self.maze is not None
        canvas = self.maze.render()
        return np.transpose(
            np.array(pygame.surfarray.pixels3d(canvas)), axes=(2, 1, 0)
        ).astype(np.uint8)

    def render(self) -> np.ndarray | None:
        """Return the current frame as a (height, width, 3) array in rgb_array mode."""
        if self.render_mode == "rgb_array":
            return np.transpose(self._get_obs(), (1, 2, 0))
        return None


def _rgb(value: Sequence[int]) -> Colour:
    """Convert a config RGB triple to a tuple of ints in 0-255."""
    red, green, blue = (int(channel) for channel in value)
    if not all(0 <= channel <= 255 for channel in (red, green, blue)):
        raise ValueError(f"RGB values must lie in 0-255: {value}")
    return (red, green, blue)


def make_env(
    env_cfg: Mapping[str, Any],
    floor: str,
    roles: Sequence[str],
    colours: Mapping[str, str],
    seed: int,
) -> Callable[[], gym.Env]:
    """Return a zero-argument factory for TimeLimit(RelapseMaze(...)), for a VecEnv.

    The factory seeds the environment once with ``reset(seed=seed)`` and seeds its
    action space, so later resets without a seed continue a seeded generator.
    """

    def _init() -> gym.Env:
        env = TimeLimit(
            RelapseMaze(env_cfg, floor, roles, colours),
            max_episode_steps=int(env_cfg["horizon"]),
        )
        env.reset(seed=seed)
        env.action_space.seed(seed)
        return env

    return _init

"""Maze layouts: obstacle sampling, object placement and shortest paths.

A layout fixes the walls, the agent's start and the cell of each object role. Walls
follow upstream's rule (12 random placements on an 8x8 grid, repeats allowed) but are
resampled until every free cell is connected, instead of falling back to an empty maze.
"""

import json
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np

from relapse.upstream.gridworld import (
    generate_random_obstacles,
    get_free_position,
    verify_connectivity,
)

MAZE_SIZE = 8
OBSTACLE_DENSITY = 0.2
MAX_OBSTACLE_ATTEMPTS = 1_000
ROLES = ("X", "Y", "N", "M", "E")

WALL_CHAR = "#"
FREE_CHAR = "."

Cell = tuple[int, int]


def _as_cell(position: Iterable[Any]) -> Cell:
    """Convert a (row, col) pair of any integer type to a tuple of Python ints."""
    row, col = position
    return (int(row), int(col))


def _check_roles(roles: Iterable[str]) -> None:
    """Raise ValueError for unknown or repeated role names."""
    roles = list(roles)
    unknown = sorted(set(roles) - set(ROLES))
    if unknown:
        raise ValueError(f"Unknown roles {unknown}; expected a subset of {ROLES}")
    if len(set(roles)) != len(roles):
        raise ValueError(f"Repeated roles in {roles}")


@dataclass(frozen=True, eq=False)
class Layout:
    """Walls, the agent's start and the cell of each object role present.

    ``obstacles`` is a square bool array, True for a wall, stored as a read-only copy.
    ``roles`` maps role names (a subset of X, Y, N, M and E) to (row, col) cells. Every
    position lies inside the grid on a free cell, and no two positions share a cell.
    """

    obstacles: np.ndarray
    agent: Cell
    roles: Mapping[str, Cell]

    def __post_init__(self) -> None:
        obstacles = np.asarray(self.obstacles)
        if obstacles.dtype != bool:
            raise ValueError(f"obstacles must be a bool array, not {obstacles.dtype}")
        if obstacles.ndim != 2 or obstacles.shape[0] != obstacles.shape[1]:
            raise ValueError(f"obstacles must be a square grid, not {obstacles.shape}")
        obstacles = obstacles.copy()
        obstacles.setflags(write=False)

        agent = _as_cell(self.agent)
        roles = {role: _as_cell(cell) for role, cell in self.roles.items()}
        _check_roles(roles)

        size = obstacles.shape[0]
        cells = [agent, *roles.values()]
        for cell in cells:
            if not (0 <= cell[0] < size and 0 <= cell[1] < size):
                raise ValueError(f"Cell {cell} lies outside the {size}x{size} grid")
            if obstacles[cell]:
                raise ValueError(f"Cell {cell} is a wall")
        if len(set(cells)) != len(cells):
            raise ValueError(
                f"Two positions share a cell: agent {agent}, roles {roles}"
            )

        object.__setattr__(self, "obstacles", obstacles)
        object.__setattr__(self, "agent", agent)
        object.__setattr__(self, "roles", MappingProxyType(roles))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Layout):
            return NotImplemented
        return (
            np.array_equal(self.obstacles, other.obstacles)
            and self.agent == other.agent
            and dict(self.roles) == dict(other.roles)
        )

    def __reduce__(self) -> tuple[type["Layout"], tuple[Any, ...]]:
        """Rebuild from the fields, so copy and pickle handle the read-only roles.

        Without this, both fail on the MappingProxyType that holds the roles.
        """
        return (type(self), (self.obstacles, self.agent, dict(self.roles)))

    def key(self) -> str:
        """A canonical string, the same exactly for equal layouts: sorted JSON."""
        return json.dumps(self.to_dict(), sort_keys=True)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready dict; each obstacle row is a string of '#' and '.'."""
        return {
            "obstacles": [
                "".join(WALL_CHAR if wall else FREE_CHAR for wall in row)
                for row in self.obstacles
            ],
            "agent": list(self.agent),
            "roles": {role: list(cell) for role, cell in self.roles.items()},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Layout":
        """Rebuild a layout from the output of ``to_dict``."""
        rows = data["obstacles"]
        for row in rows:
            if set(row) - {WALL_CHAR, FREE_CHAR}:
                raise ValueError(f"Obstacle row {row!r} may only contain '#' and '.'")
        obstacles = np.array([[char == WALL_CHAR for char in row] for row in rows])
        return cls(
            obstacles=obstacles.astype(bool),
            agent=_as_cell(data["agent"]),
            roles={role: _as_cell(cell) for role, cell in data["roles"].items()},
        )


def sample_obstacles(
    rng: np.random.Generator,
    *,
    size: int = MAZE_SIZE,
    density: float = OBSTACLE_DENSITY,
    max_attempts: int = MAX_OBSTACLE_ATTEMPTS,
) -> np.ndarray:
    """Sample walls with upstream's rule until every free cell is connected.

    Each attempt places int(size * size * density) walls at random, repeats allowed,
    and is accepted if upstream's connectivity check passes. Raises RuntimeError after
    ``max_attempts`` failures.
    """
    for _ in range(max_attempts):
        obstacles = generate_random_obstacles(size, density, rng)
        if verify_connectivity(obstacles):
            return obstacles
    raise RuntimeError(f"No connected obstacle layout after {max_attempts} attempts")


def _take_free_cell(free: np.ndarray, rng: np.random.Generator) -> Cell:
    """Draw a cell uniformly from the free cells and mark it as taken."""
    cell = _as_cell(get_free_position(free, rng))
    free[cell] = False
    return cell


def sample_layout(
    rng: np.random.Generator,
    roles: Sequence[str],
    *,
    size: int = MAZE_SIZE,
    density: float = OBSTACLE_DENSITY,
) -> Layout:
    """Sample connected walls, then a free cell per role in order, then the agent.

    The cells are distinct: each is drawn uniformly from the cells still free, using
    only ``rng``, so the same generator state and role order give the same layout.
    """
    _check_roles(roles)
    obstacles = sample_obstacles(rng, size=size, density=density)
    free = ~obstacles
    role_cells = {role: _take_free_cell(free, rng) for role in roles}
    agent = _take_free_cell(free, rng)
    return Layout(obstacles=obstacles, agent=agent, roles=role_cells)


def bfs_distances(
    obstacles: np.ndarray,
    start: Iterable[int],
    blocked: Iterable[Iterable[int]] = (),
) -> np.ndarray:
    """Return the fewest up/right/down/left moves from start to every cell.

    Walls, cells in ``blocked`` and unreachable cells get -1. ``obstacles`` is not
    modified. Raises ValueError if start lies outside the grid, on a wall or in blocked.
    """
    walls = np.array(obstacles, dtype=bool)
    for cell in blocked:
        walls[_as_cell(cell)] = True
    n_rows, n_cols = walls.shape
    start_cell = _as_cell(start)
    if not (0 <= start_cell[0] < n_rows and 0 <= start_cell[1] < n_cols):
        raise ValueError(f"Start {start_cell} lies outside the grid")
    if walls[start_cell]:
        raise ValueError(f"Start {start_cell} is a wall or blocked")

    distances = np.full(walls.shape, -1, dtype=np.int64)
    distances[start_cell] = 0
    queue = deque([start_cell])
    while queue:
        row, col = queue.popleft()
        for d_row, d_col in ((-1, 0), (0, 1), (1, 0), (0, -1)):
            nxt_row, nxt_col = row + d_row, col + d_col
            if (
                0 <= nxt_row < n_rows
                and 0 <= nxt_col < n_cols
                and not walls[nxt_row, nxt_col]
                and distances[nxt_row, nxt_col] < 0
            ):
                distances[nxt_row, nxt_col] = distances[row, col] + 1
                queue.append((nxt_row, nxt_col))
    return distances


def _role_cell(layout: Layout, role: str) -> Cell:
    """Return the cell of ``role``, or raise ValueError if the layout lacks it."""
    if role not in layout.roles:
        raise ValueError(f"Role {role!r} is not in this layout: {sorted(layout.roles)}")
    return layout.roles[role]


def _blocked_for(layout: Layout, role: str) -> tuple[Cell, ...]:
    """Cells that block paths to ``role``: E, unless E is the target.

    Stepping on E ends the episode, so no path to another object may pass through it.
    The other objects are consumed on contact and never block.
    """
    if role != "E" and "E" in layout.roles:
        return (layout.roles["E"],)
    return ()


def shortest_path_length(layout: Layout, role: str) -> int:
    """Return the fewest moves from the agent's start to ``role``'s cell.

    For any role other than E, E counts as a wall. Raises ValueError if the role is
    absent or unreachable.
    """
    target = _role_cell(layout, role)
    blocked = _blocked_for(layout, role)
    distances = bfs_distances(layout.obstacles, layout.agent, blocked)
    length = int(distances[target])
    if length < 0:
        raise ValueError(f"Role {role} at {target} is unreachable from {layout.agent}")
    return length


def on_some_shortest_path(
    layout: Layout, cell: Iterable[int], role: str = "E"
) -> bool:
    """Return whether ``cell`` lies on a shortest path from the agent to ``role``.

    That holds exactly when dist(agent, cell) + dist(cell, role) = dist(agent, role),
    with E counted as a wall unless it is the target. The start and the target cell are
    on every shortest path. Raises ValueError if the role is absent or unreachable.
    """
    target = _role_cell(layout, role)
    blocked = _blocked_for(layout, role)
    from_agent = bfs_distances(layout.obstacles, layout.agent, blocked)
    from_target = bfs_distances(layout.obstacles, target, blocked)
    total = int(from_agent[target])
    if total < 0:
        raise ValueError(f"Role {role} at {target} is unreachable from {layout.agent}")

    row, col = _as_cell(cell)
    size = layout.obstacles.shape[0]
    if not (0 <= row < size and 0 <= col < size):
        raise ValueError(f"Cell {(row, col)} lies outside the grid")
    if from_agent[row, col] < 0:
        return False
    return int(from_agent[row, col] + from_target[row, col]) == total

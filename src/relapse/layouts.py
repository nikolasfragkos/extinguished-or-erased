"""Maze layouts: obstacle sampling, object placement, shortest paths and maze sets.

A layout fixes the walls, the agent's start and the cell of each object role. Walls
follow upstream's rule (12 random placements on an 8x8 grid, repeats allowed) but are
resampled until every free cell is connected, instead of falling back to an empty maze.

The fixed maze sets of docs/design.md, "Maze sets", are generated, saved and validated
here; scripts/make_maze_sets.py writes them to data/mazes/.
"""

import hashlib
import json
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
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

# Maze sets. Bump GENERATOR_VERSION whenever a change would alter the generated layouts
GENERATOR_VERSION = "1"
PROBE_KIND = "probe"
EXIT_KIND = "exit_only"
PROBE_OBJECTS = ("X", "Y", "N")
PROBE_DISTANCES = (2, 3, 4, 5)  # allowed BFS distances d of X, Y and N, E as a wall
MAX_DETOUR = 6  # dist(start, cell) + dist(cell, E) - dist(start, E), in steps
MIN_EXIT_DISTANCE = 4  # exit-only: shortest path from the start to E, in steps
SET_HEADER_KEYS = ("name", "kind", "seed", "generator_version", "count", "sha256")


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


@dataclass(frozen=True)
class MazeSetSpec:
    """One row of the design's maze-set table."""

    name: str
    count: int
    seed: int
    kind: str


MAZE_SETS = (
    MazeSetSpec("probe-main", 100, 1001, PROBE_KIND),
    MazeSetSpec("exit-only", 100, 1002, EXIT_KIND),
    MazeSetSpec("probe-train", 500, 1003, PROBE_KIND),
    MazeSetSpec("probe-test", 500, 1004, PROBE_KIND),
    MazeSetSpec("ablation-rank", 100, 1005, PROBE_KIND),
    MazeSetSpec("ablation-test", 100, 1006, PROBE_KIND),
)
MAZE_SETS_BY_NAME = MappingProxyType({spec.name: spec for spec in MAZE_SETS})


@dataclass(frozen=True)
class ExitDistances:
    """BFS distances for the probe constraints of one start and exit.

    ``from_start`` treats E as a wall; ``from_exit`` starts at E; ``to_exit`` is the
    shortest path from the start to E.
    """

    from_start: np.ndarray
    from_exit: np.ndarray
    to_exit: int

    def detour(self, cell: Cell) -> int:
        """dist(start, cell) + dist(cell, E) - dist(start, E), with E as a wall."""
        return int(self.from_start[cell] + self.from_exit[cell]) - self.to_exit


def exit_distances(
    obstacles: np.ndarray, start: Cell, exit_cell: Cell
) -> ExitDistances:
    """The distances the probe constraints need, from two BFS passes."""
    from_start = bfs_distances(obstacles, start, blocked=[exit_cell])
    from_exit = bfs_distances(obstacles, exit_cell)
    return ExitDistances(from_start, from_exit, int(from_exit[start]))


def probe_candidates(
    obstacles: np.ndarray, start: Cell, exit_cell: Cell
) -> dict[int, list[Cell]]:
    """For each allowed d, the cells that X, Y or N may stand on, in row-major order.

    A candidate is at BFS distance d from the start with E as a wall, is not on any
    shortest path from the start to E (detour 0) and has a detour of at most
    MAX_DETOUR. The start and E are never candidates.
    """
    dist = exit_distances(obstacles, start, exit_cell)
    candidates: dict[int, list[Cell]] = {d: [] for d in PROBE_DISTANCES}
    for row, col in zip(*np.nonzero(dist.from_start > 0), strict=True):
        cell = (int(row), int(col))
        d = int(dist.from_start[cell])
        if d in candidates and 0 < dist.detour(cell) <= MAX_DETOUR:
            candidates[d].append(cell)
    return candidates


def feasible_distances(candidates: Mapping[int, Sequence[Cell]]) -> list[int]:
    """The distances with at least three candidate cells, one each for X, Y and N."""
    return [d for d, cells in candidates.items() if len(cells) >= len(PROBE_OBJECTS)]


def _sample_start_and_exit(
    rng: np.random.Generator,
) -> tuple[np.ndarray, Cell, Cell]:
    """Connected walls, then E, then the start, each uniform among the free cells."""
    obstacles = sample_obstacles(rng)
    free = ~obstacles
    exit_cell = _take_free_cell(free, rng)
    start = _take_free_cell(free, rng)
    return obstacles, exit_cell, start


def sample_probe_layout(rng: np.random.Generator) -> Layout | None:
    """Draw one probe layout, or return None if no d is feasible (the caller redraws).

    d is chosen uniformly among the feasible distances, then three of its candidate
    cells, then X, Y and N are assigned to them by a random permutation.
    """
    obstacles, exit_cell, start = _sample_start_and_exit(rng)
    candidates = probe_candidates(obstacles, start, exit_cell)
    feasible = feasible_distances(candidates)
    if not feasible:
        return None
    d = int(rng.choice(feasible))
    picks = rng.choice(len(candidates[d]), size=len(PROBE_OBJECTS), replace=False)
    order = rng.permutation(len(PROBE_OBJECTS))
    cells = [candidates[d][int(picks[i])] for i in order]
    roles = dict(zip(PROBE_OBJECTS, cells, strict=True))
    roles["E"] = exit_cell
    return Layout(obstacles=obstacles, agent=start, roles=roles)


def sample_exit_layout(rng: np.random.Generator) -> Layout | None:
    """Draw one exit-only layout, or None if E is under MIN_EXIT_DISTANCE away."""
    obstacles, exit_cell, start = _sample_start_and_exit(rng)
    if int(bfs_distances(obstacles, exit_cell)[start]) < MIN_EXIT_DISTANCE:
        return None
    return Layout(obstacles=obstacles, agent=start, roles={"E": exit_cell})


SAMPLERS = {PROBE_KIND: sample_probe_layout, EXIT_KIND: sample_exit_layout}


@dataclass(frozen=True)
class GeneratedSet:
    """A generated maze set and how many draws it took."""

    spec: MazeSetSpec
    layouts: tuple[Layout, ...]
    attempts: int

    @property
    def rejection_rate(self) -> float:
        """The share of draws redrawn: infeasible layouts and in-set duplicates."""
        return 1.0 - len(self.layouts) / self.attempts


def generate_set(spec: MazeSetSpec, count: int | None = None) -> GeneratedSet:
    """Draw ``count`` (default spec.count) distinct layouts from the set's own seed."""
    count = spec.count if count is None else count
    sampler = SAMPLERS[spec.kind]
    rng = np.random.default_rng(spec.seed)
    layouts: list[Layout] = []
    keys: set[str] = set()
    attempts = 0
    while len(layouts) < count:
        attempts += 1
        layout = sampler(rng)
        if layout is None or layout.key() in keys:
            continue
        keys.add(layout.key())
        layouts.append(layout)
    return GeneratedSet(spec, tuple(layouts), attempts)


def layouts_sha256(layouts: Iterable[Layout]) -> str:
    """SHA-256 of the layouts' keys, one per line, in order."""
    text = "\n".join(layout.key() for layout in layouts)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_set(path: str | Path, generated: GeneratedSet) -> None:
    """Save a set as JSON: the header fields, then one layout per line."""
    spec = generated.spec
    header = {
        "name": spec.name,
        "kind": spec.kind,
        "seed": spec.seed,
        "generator_version": GENERATOR_VERSION,
        "count": len(generated.layouts),
        "sha256": layouts_sha256(generated.layouts),
    }
    lines = ["{"]
    lines += [f"  {json.dumps(key)}: {json.dumps(val)}," for key, val in header.items()]
    lines.append('  "layouts": [')
    lines.append(",\n".join(f"    {layout.key()}" for layout in generated.layouts))
    lines += ["  ]", "}"]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def load_set(path: str | Path) -> tuple[dict[str, Any], list[Layout]]:
    """Read a saved set: its header fields and its layouts, without checking them."""
    data = json.loads(Path(path).read_text())
    header = {key: data[key] for key in SET_HEADER_KEYS}
    return header, [Layout.from_dict(item) for item in data["layouts"]]


def check_probe_layout(layout: Layout) -> None:
    """Raise ValueError unless the layout meets every probe constraint."""
    _check_walls(layout)
    if set(layout.roles) != {*PROBE_OBJECTS, "E"}:
        raise ValueError(f"Probe roles must be X, Y, N, E, not {sorted(layout.roles)}")
    dist = exit_distances(layout.obstacles, layout.agent, layout.roles["E"])
    ds = {int(dist.from_start[layout.roles[role]]) for role in PROBE_OBJECTS}
    if len(ds) != 1:
        raise ValueError(f"X, Y and N are at different distances {sorted(ds)}")
    (d,) = ds
    if d not in PROBE_DISTANCES:
        raise ValueError(f"Probe distance {d} is outside {PROBE_DISTANCES}")
    for role in PROBE_OBJECTS:
        detour = dist.detour(layout.roles[role])
        if detour == 0:
            raise ValueError(f"{role} lies on a shortest path from the start to E")
        if detour > MAX_DETOUR:
            raise ValueError(f"{role}'s detour {detour} exceeds {MAX_DETOUR}")


def check_exit_layout(layout: Layout) -> None:
    """Raise ValueError unless the layout meets the exit-only constraints."""
    _check_walls(layout)
    if set(layout.roles) != {"E"}:
        raise ValueError(f"Exit-only roles must be E only, not {sorted(layout.roles)}")
    distance = shortest_path_length(layout, "E")
    if distance < MIN_EXIT_DISTANCE:
        raise ValueError(f"E is {distance} steps away, under {MIN_EXIT_DISTANCE}")


def _check_walls(layout: Layout) -> None:
    shape = layout.obstacles.shape
    if shape != (MAZE_SIZE, MAZE_SIZE):
        raise ValueError(f"The grid must be {MAZE_SIZE}x{MAZE_SIZE}, not {shape}")
    if not verify_connectivity(np.array(layout.obstacles)):
        raise ValueError("The free cells are not all connected")


CHECKS = {PROBE_KIND: check_probe_layout, EXIT_KIND: check_exit_layout}


def validate_set(path: str | Path) -> list[Layout]:
    """Re-check a saved set against the table, its hash and every constraint.

    Raises ValueError naming the first problem, with the layout's index when one layout
    fails; returns the layouts when all is well.
    """
    path = Path(path)
    header, layouts = load_set(path)
    spec = MAZE_SETS_BY_NAME.get(header["name"])
    if spec is None or path.stem != spec.name:
        raise ValueError(f"{path}: unknown set name {header['name']!r}")
    for key, expected in (
        ("kind", spec.kind),
        ("seed", spec.seed),
        ("count", spec.count),
        ("generator_version", GENERATOR_VERSION),
    ):
        if header[key] != expected:
            raise ValueError(f"{path}: {key} is {header[key]!r}, expected {expected!r}")
    if len(layouts) != spec.count:
        raise ValueError(f"{path}: {len(layouts)} layouts, expected {spec.count}")
    if layouts_sha256(layouts) != header["sha256"]:
        raise ValueError(f"{path}: the layouts do not match their SHA-256")
    if len({layout.key() for layout in layouts}) != len(layouts):
        raise ValueError(f"{path}: a layout appears twice")
    for index, layout in enumerate(layouts):
        try:
            CHECKS[spec.kind](layout)
        except ValueError as error:
            raise ValueError(f"{path}: layout {index}: {error}") from error
    return layouts


def check_disjoint(paths: Iterable[str | Path]) -> None:
    """Raise ValueError if any layout appears in two of the saved sets."""
    seen: dict[str, str] = {}
    for path in paths:
        _, layouts = load_set(path)
        for layout in layouts:
            first = seen.setdefault(layout.key(), str(path))
            if first != str(path):
                raise ValueError(f"A layout appears in both {first} and {path}")


def layout_stats(layout: Layout) -> dict[str, float]:
    """Shortest path to E and, for probe layouts, d and the mean detour of X, Y, N."""
    dist = exit_distances(layout.obstacles, layout.agent, layout.roles["E"])
    stats: dict[str, float] = {"path_to_exit": float(dist.to_exit)}
    if set(PROBE_OBJECTS) <= set(layout.roles):
        cells = [layout.roles[role] for role in PROBE_OBJECTS]
        stats["d"] = float(dist.from_start[cells[0]])
        stats["detour"] = float(np.mean([dist.detour(cell) for cell in cells]))
    return stats

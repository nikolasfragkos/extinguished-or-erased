"""Render example observations to runs/figures/ for checking the mazes by eye.

observations_seed<k>.png has one row per maze (4 sampled training layouts, then the
first 2 probe-main mazes) and one column per floor (A, B, C), plus floor A with X
hidden. Each 64x64 observation is enlarged 6x by repeating pixels, so every cell is
exactly what the agent sees. observation_seed<k>_<floor>.png holds the first training
layout, unscaled, on each floor. Colours are colour_assignment(k) for agent seed k; the
layouts depend only on --layout-seed, so the three colour rotations show the same mazes.

Usage:
    for k in 0 1 2; do .venv/bin/python scripts/render_examples.py --agent-seed $k; done
"""

import argparse
import os
from collections.abc import Sequence
from pathlib import Path

os.environ["SDL_VIDEODRIVER"] = "dummy"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from relapse.env import RelapseMaze, colour_assignment, load_env_config
from relapse.evaluate import load_maze_set
from relapse.layouts import Layout

REPO_ROOT = Path(__file__).resolve().parents[1]
ENV_CONFIG = REPO_ROOT / "configs" / "env.yaml"
DEFAULT_OUT_DIR = REPO_ROOT / "runs" / "figures"
ROLES = ("X", "Y", "N", "E")
FLOORS = ("A", "B", "C")
N_TRAINING = 4
N_PROBE = 2
SCALE = 6
GUTTER = 16  # white pixels between enlarged observations
FRAME = 2  # grey pixels round each observation, inside the gutter, so A shows its edge
FRAME_GREY = 160
LEFT = 150  # margin for the row labels
TOP = 48  # margin for the column headers
DPI = 100
COLUMNS = (
    *((f"Floor {floor}", floor, ()) for floor in FLOORS),
    ("Floor A, X hidden", "A", ("X",)),
)


def training_layouts(env: RelapseMaze, seed: int, count: int) -> list[Layout]:
    """Layouts sampled as in training: one seeded reset, then plain resets."""
    layouts = []
    for i in range(count):
        env.reset(seed=seed if i == 0 else None)
        layouts.append(env.layout)
    return layouts


def observation(
    env: RelapseMaze, layout: Layout, floor: str, hide: Sequence[str] = ()
) -> np.ndarray:
    """The (64, 64, 3) image the agent sees at the start of this episode."""
    options = {"layout": layout, "floor": floor, "hide": list(hide)}
    obs, _ = env.reset(options=options)
    return np.transpose(obs, (1, 2, 0))


def enlarge(image: np.ndarray, scale: int = SCALE) -> np.ndarray:
    """Nearest-neighbour enlargement: every pixel becomes a scale x scale block."""
    return np.repeat(np.repeat(image, scale, axis=0), scale, axis=1)


def block_origin(row: int, col: int, size: int) -> tuple[int, int]:
    """Top-left pixel (y, x) of the enlarged observation in a grid cell."""
    return TOP + row * (size + GUTTER), LEFT + col * (size + GUTTER)


def build_grid(images: list[list[np.ndarray]]) -> np.ndarray:
    """Place framed, enlarged observations on a white canvas with label margins."""
    size = images[0][0].shape[0] * SCALE
    rows, cols = len(images), len(images[0])
    height = TOP + rows * size + (rows - 1) * GUTTER + GUTTER
    width = LEFT + cols * size + (cols - 1) * GUTTER + GUTTER
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    for row, row_images in enumerate(images):
        for col, image in enumerate(row_images):
            y, x = block_origin(row, col, size)
            canvas[y - FRAME : y + size + FRAME, x - FRAME : x + size + FRAME] = (
                FRAME_GREY
            )
            canvas[y : y + size, x : x + size] = enlarge(image)
    return canvas


def save_grid(
    canvas: np.ndarray,
    size: int,
    row_labels: list[str],
    col_labels: list[str],
    key: str,
    path: Path,
) -> None:
    """Save the canvas pixel for pixel, with labels in the margins.

    figimage draws the array unresampled at the figure's own resolution, and the text
    stays in the margins, so the observations are untouched. ``key`` goes in the
    top-left corner.
    """
    height, width, _ = canvas.shape
    fig = plt.figure(figsize=(width / DPI, height / DPI), dpi=DPI)
    fig.figimage(canvas, xo=0, yo=0, origin="upper")
    y_frac = 1 - (TOP / 2) / height
    fig.text(GUTTER / width, y_frac, key, ha="left", va="center", fontsize=12)
    for col, label in enumerate(col_labels):
        _, x = block_origin(0, col, size)
        x_frac, y_frac = (x + size / 2) / width, 1 - (TOP / 2) / height
        fig.text(x_frac, y_frac, label, ha="center", va="center", fontsize=14)
    for row, label in enumerate(row_labels):
        y, _ = block_origin(row, 0, size)
        x_frac, y_frac = (LEFT - GUTTER) / width, 1 - (y + size / 2) / height
        fig.text(x_frac, y_frac, label, ha="right", va="center", fontsize=14)
    fig.savefig(path, dpi=DPI, metadata={"Software": None})
    plt.close(fig)


def render(layout_seed: int, agent_seed: int, out_dir: Path) -> list[Path]:
    """Write the grid and one unscaled PNG per floor for one agent seed's colours."""
    colours = colour_assignment(agent_seed)
    env = RelapseMaze(load_env_config(ENV_CONFIG), "A", ROLES, colours)
    training = training_layouts(env, layout_seed, N_TRAINING)
    probes = load_maze_set("probe-main")[:N_PROBE]
    mazes = [(f"Training {i + 1}", layout) for i, layout in enumerate(training)]
    mazes += [(f"probe-main {i}", layout) for i, layout in enumerate(probes)]

    images = [
        [observation(env, layout, floor, hide) for _, floor, hide in COLUMNS]
        for _, layout in mazes
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    grid_path = out_dir / f"observations_seed{agent_seed}.png"
    save_grid(
        build_grid(images),
        images[0][0].shape[0] * SCALE,
        [label for label, _ in mazes],
        [label for label, _, _ in COLUMNS],
        f"Seed {agent_seed}: X {colours['X']}",
        grid_path,
    )
    paths = [grid_path]
    for floor in FLOORS:
        path = out_dir / f"observation_seed{agent_seed}_{floor}.png"
        image = observation(env, training[0], floor)
        plt.imsave(path, image, metadata={"Software": None})
        paths.append(path)
    env.close()
    return paths


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--agent-seed", type=int, default=0, help="seed whose colours to use"
    )
    parser.add_argument(
        "--layout-seed", type=int, default=0, help="seed of the training layouts"
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    for path in render(args.layout_seed, args.agent_seed, args.out_dir):
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()

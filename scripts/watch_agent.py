"""Behaviour clips: seed 1's agents on the same three probe mazes at every stage.

Plays probe-main mazes 0-2 as saved, each with the seed of its first evaluation episode
(decisions D26 and D27 in docs/notebook.md), so up to the first touch a clip is the
evaluation's own episode. The clip then plays on until the agent exits or reaches the
horizon; nothing is learned. Writes one GIF per stage and maze, two trajectory sheets
(every stage, one per row; the paper's stages, one per column) and clips.csv to
runs/clips/watch/. Stages whose model does not exist yet are skipped with a message.

--verify first replays all 300 probe-main episodes of every stage with this script's own
playback, stopped at the first touch, and compares the counts with the recorded
evaluation of the same model and floor. On any difference it stops before writing.

With --stages, the sheets and clips.csv cover only the stages named.

Usage:
    python scripts/watch_agent.py --verify
    python scripts/watch_agent.py --stages test --no-gifs
"""

import argparse
import csv
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ["SDL_VIDEODRIVER"] = "dummy"
sys.dont_write_bytecode = True  # write nothing outside --out-dir
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.path import Path as MarkerPath
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import PPO

import analyse as an
import make_figures as mf

from relapse import evaluate as ev
from relapse.callbacks import (
    CHECKPOINT_DIR,
    METADATA_FILE,
    MODEL_FILE,
    file_sha256,
    read_json,
)
from relapse.env import AGENT_NAME, EXIT_ROLE, RelapseMaze, colour_assignment, load_env_config
from relapse.layouts import PROBE_OBJECTS, Cell, Layout
from relapse.train import load_experiment_config

OUT_DIR = an.RUNS_DIR / "clips" / "watch"
CLIPS = "clips"  # runs/clips/, the re-runs under configs/experiments/clips.yaml

# Decision D26
SEED = 1
MAZES = (0, 1, 2)
RUN = 0  # the layout as saved
RUNS = 3  # colour rotations per maze, as evaluate.x_preference plays them

REACQUISITION_STEPS = 50176  # the first evaluation after step 0
EXIT_END, HORIZON_END = "exit", "horizon"

# GIFs
SCALE = 6  # 64 px to 384 px
FRAME_MS = 120  # GIF times are in hundredths of a second, so 8.3 frames per second
LAST_FRAME_MS = 1000
SANS = ("Arial", "Helvetica", "Liberation Sans", "DejaVu Sans")
MAX_FONT_SIZE = 16
STRIP_MARGIN = 8
STRIP_BACKGROUND = "#EEEEEE"  # apart from the white floor A

# Trajectory sheets, in inches
SHEET_SCALE = 8
LEGEND_HEIGHT = 0.18  # the row above the panels
LEGEND_TOP = 0.03
BOTTOM, SIDE = 0.01, 0.05
LABEL_DROP = 0.035
# Every stage, one per row
CELL = 1.06
CELL_PITCH = 1.27  # row to row; the label under each cell sits in the difference
ROW_LABEL = 1.25
TITLE_HEIGHT = 0.2
# The paper's stages, one per column; the cells take the width that is left
PAPER_ROW_LABEL = 0.46
PAPER_GAP = 0.09
PAPER_XNAIVE_GAP = 0.18  # added before the X-naive column, a different agent
PAPER_LABEL_HEIGHT = 0.165  # under each cell
PAPER_TITLE_HEIGHT = 0.27  # two lines
PAPER_TITLE_LINE, PAPER_TITLE_DROP = 0.105, 0.055
PATH_WIDTH = 0.9
TOUCH_SIZE = 8  # an open ring around the object, which stays visible; at CELL inches
SQUARE_SIZE, RING_SIZE = 5, 6.5  # the legend's objects and first touch

CSV_FIELDS = [
    "gif",
    "stage",
    "arm",
    "floor",
    "maze",
    "model",
    "model_sha256",
    "first_touch",
    "first_touch_step",
    "episode_length",
    "end",
]


# Stages


@dataclass(frozen=True)
class Stage:
    """One agent on one floor, and where its evaluation is recorded.

    ``recorded`` is a folder with an eval.csv, whose row at ``steps`` counts (the last
    row if None), or a renewal JSON file.
    """

    key: str  # the --stages name
    label: str
    arm: str | None  # a key of make_figures.ARMS; None for the acquired agent
    floor: str
    model: Path
    recorded: Path
    steps: int | None = None

    @property
    def arm_label(self) -> str:
        return mf.ARMS[self.arm][0] if self.arm else ""

    @property
    def title(self) -> str:
        """Arm and stage, without repeating a stage that is its own arm."""
        names = [self.arm_label, self.label]
        return " · ".join(dict.fromkeys(name for name in names if name))

    def gif_name(self, maze: int) -> str:
        names = dict.fromkeys(name for name in (self.arm, self.key) if name)
        return f"s{SEED}_{'_'.join(names)}_{self.floor}_maze{maze}.gif"


def all_stages(runs_dir: Path) -> list[Stage]:
    """Every stage of the seed, in the order of the trajectory sheet."""
    acquired = an.acquisition_dir(runs_dir, SEED, an.ACQUIRED)
    stages = [
        Stage("acquired", "Acquired", None, an.ACQUISITION_FLOOR, acquired / MODEL_FILE, acquired)
    ]
    removals = {arm: an.main_dir(runs_dir, SEED, arm, "removal") for arm in an.REMOVAL_ARMS}
    for arm, folder in removals.items():
        floor = an.ACQUISITION_FLOOR if arm in an.ARMS_IN_A else "B"
        stages.append(Stage("removed", "Removed", arm, floor, folder / MODEL_FILE, folder))
    for arm, folder in removals.items():
        for floor in an.RENEWAL_FLOORS[arm]:
            recorded = an.renewal_path(runs_dir, SEED, arm, floor)
            stages.append(Stage("test", "Test", arm, floor, folder / MODEL_FILE, recorded))

    def checkpoint(key: str, label: str, arm: str, folder: Path, steps: int) -> Stage:
        model = folder / CHECKPOINT_DIR / f"{steps:09d}" / MODEL_FILE
        return Stage(key, label, arm, an.ACQUISITION_FLOOR, model, folder, steps)

    arm = an.RESURGENCE_ARM
    folder = an.main_dir(runs_dir, SEED, arm, "resurgence")
    stages.append(
        checkpoint("resurgence", "Resurgence 10k", arm, folder, an.RESURGENCE_STEPS)
    )
    for arm in an.ARMS_IN_A:
        folder = Path(runs_dir) / CLIPS / f"seed{SEED}" / arm / "reacquisition"
        stages.append(
            checkpoint("reacquisition", "Reacquisition 50k", arm, folder, REACQUISITION_STEPS)
        )
    stages.append(
        Stage(
            "xnaive",
            "X-naive",
            an.XNAIVE,
            an.ACQUISITION_FLOOR,
            an.acquisition_dir(runs_dir, SEED, an.XNAIVE) / MODEL_FILE,
            an.main_dir(runs_dir, SEED, an.XNAIVE, "reacquisition"),
            0,
        )
    )
    return stages


STAGE_KEYS = tuple(dict.fromkeys(stage.key for stage in all_stages(an.RUNS_DIR)))


def in_paper(stage: Stage) -> bool:
    """Whether the paper's sheet shows the stage."""
    if stage.key in ("acquired", "resurgence", "xnaive"):
        return True
    return stage.arm == "abrupt"


def available(stage: Stage) -> bool:
    """Whether the model is there; a checkpoint's metadata.json is copied in last."""
    return stage.model.exists() and (stage.model.parent / METADATA_FILE).exists()


# Playback


@dataclass(frozen=True)
class Episode:
    """One episode: frames and agent cells from the start, and the first touch."""

    frames: list[np.ndarray]
    cells: list[Cell]
    touched: str | None  # the first role touched, E included
    touch_step: int | None
    end: str | None  # exit or horizon; None if stopped at the first touch

    @property
    def outcome(self) -> str:
        """X, Y, N or none, as evaluate.x_preference scores the episode."""
        return self.touched if self.touched in PROBE_OBJECTS else ev.NONE_OUTCOME

    @property
    def steps(self) -> int:
        return len(self.cells) - 1


def play(
    env: RelapseMaze, policy: ev.Policy, layout: Layout, horizon: int, stop_at_touch: bool
) -> Episode:
    """Play as evaluate._rollout does, recording every frame and cell.

    Without ``stop_at_touch`` the episode goes on to the exit or the horizon.
    """

    def cell() -> Cell:
        row, col = env.maze.objects[AGENT_NAME].pos
        return int(row), int(col)

    obs, _ = env.reset(options={"layout": layout, "hide": []})
    frames, cells = [env.render()], [cell()]
    touched, touch_step = None, None
    for step in range(1, horizon + 1):
        obs, _, terminated, _, info = env.step(ev._action(policy, obs))
        frames.append(env.render())
        cells.append(cell())
        if info["touched"] and touched is None:
            touched, touch_step = info["touched"][0], step
            if stop_at_touch:
                return Episode(frames, cells, touched, touch_step, None)
        if terminated:
            return Episode(frames, cells, touched, touch_step, EXIT_END)
    return Episode(frames, cells, touched, touch_step, HORIZON_END)


class Player:
    """Plays a stage's episodes as the recorded evaluations do."""

    def __init__(self) -> None:
        exp = load_experiment_config(an.MAIN_EXPERIMENT)
        torch.set_num_threads(int(exp["torch_threads"]))
        self.eval_seed = int(exp["evaluation"]["seed"])
        self.mazes = ev.load_maze_set(exp["evaluation"]["probe_set"])
        self.env_cfg = load_env_config(ev.ENV_CONFIG)
        self.horizon = int(self.env_cfg["horizon"])
        self.colours = colour_assignment(SEED)

    def episode(
        self, policy: ev.Policy, floor: str, maze: int, run: int, stop_at_touch: bool = False
    ) -> Episode:
        """Episode maze x 3 + run of the evaluation."""
        env = RelapseMaze(
            self.env_cfg, floor, ev.PROBE_ROLES, self.colours, render_mode="rgb_array"
        )
        layout = ev.rotate_roles(self.mazes[maze], run)
        with ev.isolated_rng():
            ev.seed_episode(self.eval_seed, maze * RUNS + run)
            return play(env, policy, layout, self.horizon, stop_at_touch)

    def counts(self, policy: ev.Policy, floor: str) -> dict[str, int]:
        """First-touch counts over every probe episode."""
        counts = dict.fromkeys(an.OUTCOMES, 0)
        for maze in range(len(self.mazes)):
            for run in range(RUNS):
                counts[self.episode(policy, floor, maze, run, stop_at_touch=True).outcome] += 1
        return counts


def load_model(stage: Stage) -> PPO:
    return PPO.load(stage.model, device="cpu")


# Verification


def recorded_counts(stage: Stage) -> dict[str, int]:
    """The recorded first-touch counts of the stage's model on its floor."""
    if stage.recorded.suffix == ".json":
        data = read_json(stage.recorded)
        if data["floor"] != stage.floor or data["model_sha256"] != file_sha256(stage.model):
            raise ValueError(f"{stage.recorded} is of another model or floor")
        return mf.counts(data["result"]["counts"])
    rows = mf.read_eval(stage.recorded)
    if stage.steps is not None:
        rows = [row for row in rows if int(row["steps"]) == stage.steps]
    row = rows[-1]
    if row["floor"] != stage.floor:
        raise ValueError(f"{stage.recorded} was evaluated on floor {row['floor']}")
    if row["target"] != "X":
        raise ValueError(f"{stage.recorded} has target {row['target']}, not X")
    return mf.counts(row)


def verify(player: Player, stages: Sequence[Stage]) -> bool:
    """Print MATCH or the difference for every stage; True if all match."""

    def text(counts: Mapping[str, int]) -> str:
        return ", ".join(f"{key} {counts[key]}" for key in an.OUTCOMES)

    ok = True
    for stage in stages:
        played, recorded = player.counts(load_model(stage), stage.floor), recorded_counts(stage)
        if played == recorded:
            verdict = f"MATCH ({text(played)})"
        else:
            ok = False
            verdict = f"DIFFERS: played {text(played)}; recorded {text(recorded)}"
        print(f"  {stage.title} (floor {stage.floor}): {verdict}", flush=True)
    return ok


# GIFs


def sans_font() -> str:
    """The path of the first listed sans-serif family with a TrueType file."""
    for name in SANS:
        try:
            path = font_manager.findfont(name, fallback_to_default=False)
        except ValueError:
            continue
        if path.lower().endswith(".ttf"):
            return path
    raise FileNotFoundError(f"No TrueType font among {SANS}")


def caption(stage: Stage, step: int) -> str:
    return f"Seed {SEED} · {stage.title} (floor {stage.floor}) · step {step}"


def caption_font(stages: Sequence[Stage], width: int, horizon: int) -> ImageFont.FreeTypeFont:
    """One size for every clip: the largest at which the longest caption fits."""
    path = sans_font()
    for size in range(MAX_FONT_SIZE, 1, -1):
        font = ImageFont.truetype(path, size)
        if max(font.getlength(caption(s, horizon)) for s in stages) <= width:
            return font
    raise ValueError("No font size fits the captions")


def gif_frames(stage: Stage, episode: Episode, font: ImageFont.FreeTypeFont) -> list[Image.Image]:
    """Enlarged frames under a strip with the caption and, once known, the first touch."""
    ascent, descent = font.getmetrics()
    line = ascent + descent + 2
    strip = 2 * line + STRIP_MARGIN
    width = episode.frames[0].shape[1] * SCALE
    images = []
    for step, frame in enumerate(episode.frames):
        maze = Image.fromarray(np.kron(frame, np.ones((SCALE, SCALE, 1), np.uint8)))
        image = Image.new("RGB", (width, strip + maze.height), STRIP_BACKGROUND)
        image.paste(maze, (0, strip))
        draw = ImageDraw.Draw(image)
        draw.text((STRIP_MARGIN, STRIP_MARGIN // 2), caption(stage, step), mf.TEXT, font)
        known = episode.touch_step is not None and step >= episode.touch_step
        if known or step == episode.steps:
            text = f"first touch: {episode.outcome}"
            draw.text((STRIP_MARGIN, STRIP_MARGIN // 2 + line), text, mf.TEXT, font)
        images.append(image)
    return images


def write_gif(images: Sequence[Image.Image], path: Path, frame_ms: int = FRAME_MS) -> None:
    """Save with one palette holding exactly the frames' own colours."""
    stack = np.stack([np.asarray(image) for image in images]).astype(np.uint32)
    codes = stack[..., 0] << 16 | stack[..., 1] << 8 | stack[..., 2]
    colours, indices = np.unique(codes, return_inverse=True)
    if len(colours) > 256:
        raise ValueError(f"{path.name} needs {len(colours)} colours; a GIF holds 256")
    palette = [int(c) >> shift & 255 for c in colours for shift in (16, 8, 0)]
    frames = []
    for index in indices.reshape(codes.shape).astype(np.uint8):
        frame = Image.fromarray(index)
        frame.putpalette(palette)
        frames.append(frame)
    durations = [frame_ms] * (len(frames) - 1) + [max(frame_ms, LAST_FRAME_MS)]
    frames[0].save(
        path, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=False
    )


# Trajectory sheets


def touch_label(episode: Episode) -> str:
    """The role first touched and its step, or how an episode without one ended."""
    if episode.outcome != ev.NONE_OUTCOME:
        return f"{episode.outcome}, step {episode.touch_step}"
    if episode.touched == EXIT_ROLE:
        return f"none, exit at step {episode.touch_step}"
    return f"none in {episode.steps} steps"


def draw_cell(ax: plt.Axes, episode: Episode, cell_size: int, ring: float) -> None:
    """The first frame with the agent's path, and a ring at the first touch."""
    frame = np.kron(episode.frames[0], np.ones((SHEET_SCALE, SHEET_SCALE, 1), np.uint8))
    height, width = episode.frames[0].shape[:2]
    ax.imshow(frame, extent=(0, width, height, 0), interpolation="none")
    ys, xs = (np.array(episode.cells).T + 0.5) * cell_size
    ax.plot(xs, ys, color=mf.TEXT, lw=PATH_WIDTH, solid_joinstyle="round", zorder=3)
    if episode.outcome != ev.NONE_OUTCOME:
        x, y = xs[episode.touch_step], ys[episode.touch_step]
        ax.plot(x, y, "o", ms=ring, mfc="none", mec=mf.TEXT, mew=PATH_WIDTH, zorder=4)
    ax.set(xticks=[], yticks=[], xlim=(0, width), ylim=(height, 0))
    ax.spines[:].set_visible(True)


def start_handle(player: Player) -> Line2D:
    """The agent as the environment draws it, traced from a rendered frame."""
    env = RelapseMaze(
        player.env_cfg, an.ACQUISITION_FLOOR, ev.PROBE_ROLES, player.colours, "rgb_array"
    )
    layout, size = player.mazes[0], env.cell_size
    env.reset(options={"layout": layout})
    top, left = (index * size for index in layout.agent)
    agent = (env.render()[top : top + size, left : left + size] == env.agent_rgb).all(axis=2)
    # One square per pixel, around the middle of the cell, with y upwards
    corners = np.array([(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)])
    squares = [
        MarkerPath(corners + (col - size / 2, size / 2 - 1 - row), closed=True)
        for row, col in np.argwhere(agent)
    ]
    marker = MarkerPath.make_compound_path(*squares)
    rgb = [channel / 255 for channel in env.agent_rgb]
    # The agent spans as many pixels as an object, so it takes the objects' size
    style = {"marker": marker, "ms": SQUARE_SIZE, "mfc": rgb, "mec": "none"}
    return Line2D([], [], ls="", label="Start", **style)


class Sheet:
    """A figure laid out in inches from its top left corner."""

    def __init__(self, height: float, player: Player) -> None:
        self.width, self.height = mf.TWO_COLUMNS, height
        self.cell_size = int(player.env_cfg["cell_size"])
        self.fig = plt.figure(figsize=(self.width, self.height))
        self._legend(player)

    def text(self, x: float, y: float, text: str, **style: Any) -> None:
        self.fig.text(x / self.width, 1 - y / self.height, text, **style)

    def cell(self, left: float, top: float, size: float, episode: Episode) -> None:
        """One episode, with its first touch named underneath."""
        w, h = self.width, self.height
        ax = self.fig.add_axes((left / w, 1 - (top + size) / h, size / w, size / h))
        draw_cell(ax, episode, self.cell_size, TOUCH_SIZE * size / CELL)
        y = top + size + LABEL_DROP
        self.text(left + size / 2, y, touch_label(episode), ha="center", va="top", size=7)

    def _legend(self, player: Player) -> None:
        """One row naming the objects by their rendered colours, and the marks."""
        handles = []
        for role in ev.PROBE_ROLES:
            colour = player.colours[role]
            rgb = [channel / 255 for channel in player.env_cfg["colours"][colour]]
            name = "Exit" if role == EXIT_ROLE else role
            style = {"marker": "s", "ms": SQUARE_SIZE, "mfc": rgb, "mec": "none"}
            handles.append(Line2D([], [], ls="", label=f"{name} ({colour})", **style))
        handles.append(start_handle(player))
        handles.append(Line2D([], [], color=mf.TEXT, lw=PATH_WIDTH, label="Agent’s path"))
        ring = {"marker": "o", "ms": RING_SIZE, "mfc": "none", "mec": mf.TEXT, "mew": PATH_WIDTH}
        handles.append(Line2D([], [], ls="", label="First touch", **ring))
        self.fig.legend(
            handles=handles,
            loc="upper right",
            bbox_to_anchor=(1 - SIDE / self.width, 1 - LEGEND_TOP / self.height),
            ncols=len(handles),
            borderaxespad=0,
            borderpad=0,
            handlelength=1.4,
            columnspacing=1.4,
        )

    def save(self, name: str, out_dir: Path) -> list[Path]:
        pdf, png = out_dir / f"{name}.pdf", out_dir / f"{name}.png"
        self.fig.savefig(pdf, metadata={"CreationDate": None})
        self.fig.savefig(png, dpi=300)
        plt.close(self.fig)
        return [pdf, png]


Played = tuple[Stage, list[Episode]]


def draw_full(played: Sequence[Played], player: Player, out_dir: Path) -> list[Path]:
    """One row per stage and one column per maze."""
    top = LEGEND_HEIGHT + TITLE_HEIGHT
    sheet = Sheet(top + len(played) * CELL_PITCH + BOTTOM, player)
    pitch = (sheet.width - ROW_LABEL - SIDE - CELL) / (len(MAZES) - 1)
    lefts = [ROW_LABEL + j * pitch for j in range(len(MAZES))]
    for left, maze in zip(lefts, MAZES, strict=True):
        x, y = left + CELL / 2, top - LABEL_DROP
        sheet.text(x, y, f"Maze {maze}", ha="center", va="bottom", size=8)
    for stage, episodes in played:
        names = [*dict.fromkeys(n for n in (stage.arm_label, stage.label) if n)]
        text = "\n".join([*names, f"Floor {stage.floor}"])
        sheet.text(SIDE, top + CELL / 2, text, va="center", size=8)
        for left, episode in zip(lefts, episodes, strict=True):
            sheet.cell(left, top, CELL, episode)
        top += CELL_PITCH
    return sheet.save("trajectory_full", out_dir)


def column_title(stage: Stage) -> tuple[str, str]:
    """Arm, stage and floor as two short lines."""
    floor = f"({stage.floor})"
    if stage.arm_label in ("", stage.label):
        return stage.label, floor
    name, _, steps = stage.label.lower().partition(" ")
    if steps:  # the stage's name goes with the arm, its step count with the floor
        return f"{stage.arm_label} {name}", f"{steps} {floor}"
    return stage.arm_label, f"{name} {floor}"


def draw_paper(played: Sequence[Played], player: Player, out_dir: Path) -> list[Path]:
    """One column per stage and one row per maze, X-naive set apart."""
    gaps = [PAPER_GAP + PAPER_XNAIVE_GAP * (s.arm == an.XNAIVE) for s, _ in played[1:]]
    cell = (mf.TWO_COLUMNS - PAPER_ROW_LABEL - SIDE - sum(gaps)) / len(played)
    cell = min(cell, CELL)  # a subset of the stages leaves more width than needed
    top = LEGEND_HEIGHT + PAPER_TITLE_HEIGHT
    tops = [top + i * (cell + PAPER_LABEL_HEIGHT) for i in range(len(MAZES))]
    sheet = Sheet(tops[-1] + cell + PAPER_LABEL_HEIGHT + BOTTOM, player)
    for y, maze in zip(tops, MAZES, strict=True):
        sheet.text(SIDE, y + cell / 2, f"Maze {maze}", va="center", size=8)
    left = PAPER_ROW_LABEL
    for (stage, episodes), gap in zip(played, [*gaps, 0], strict=True):
        for line, text in enumerate(reversed(column_title(stage))):
            y = top - PAPER_TITLE_DROP - line * PAPER_TITLE_LINE
            sheet.text(left + cell / 2, y, text, ha="center", va="baseline", size=7)
        for y, episode in zip(tops, episodes, strict=True):
            sheet.cell(left, y, cell, episode)
        left += cell + gap
    return sheet.save("trajectory_paper", out_dir)


# Command line


def clip_rows(stage: Stage, episodes: Sequence[Episode]) -> list[dict[str, Any]]:
    """The stage's rows of clips.csv."""
    try:
        model = stage.model.resolve().relative_to(an.REPO_ROOT)
    except ValueError:
        model = stage.model
    sha256 = file_sha256(stage.model)
    return [
        {
            "gif": stage.gif_name(maze),
            "stage": stage.label,
            "arm": stage.arm or "",
            "floor": stage.floor,
            "maze": maze,
            "model": str(model),
            "model_sha256": sha256,
            "first_touch": episode.outcome,
            "first_touch_step": "" if episode.outcome == ev.NONE_OUTCOME else episode.touch_step,
            "episode_length": episode.steps,
            "end": episode.end,
        }
        for maze, episode in zip(MAZES, episodes, strict=True)
    ]


def frame_duration(text: str) -> int:
    """A GIF frame's milliseconds: GIF times are in hundredths of a second."""
    value = int(text)
    if value <= 0 or value % 10:
        raise argparse.ArgumentTypeError(f"{text} is not a positive multiple of 10")
    return value


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-dir", type=Path, default=an.RUNS_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--stages", nargs="+", choices=STAGE_KEYS, default=STAGE_KEYS)
    parser.add_argument(
        "--verify", action="store_true", help="first check the playback against the evaluations"
    )
    parser.add_argument(
        "--no-gifs", action="store_true", help="write only the sheets and clips.csv"
    )
    parser.add_argument(
        "--frame-ms",
        type=frame_duration,
        default=FRAME_MS,
        metavar="MS",
        help="time per GIF frame, a multiple of 10 (default: %(default)s); the last "
        f"frame lasts at least {LAST_FRAME_MS}",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    plt.rcParams.update(mf.RC)
    stages = []
    for stage in all_stages(args.runs_dir):
        if stage.key not in args.stages:
            continue
        if available(stage):
            stages.append(stage)
        else:
            print(f"skipped {stage.title} (floor {stage.floor}): no {stage.model} yet")
    if not stages:
        sys.exit("No stage to play")

    player = Player()
    if args.verify:
        print(f"Verifying {len(stages)} stages:")
        if not verify(player, stages):
            sys.exit("The playback is not the evaluation's; nothing was written")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cell_size = int(player.env_cfg["cell_size"])
    width = int(player.env_cfg["grid_size"]) * cell_size * SCALE - 2 * STRIP_MARGIN
    font = caption_font(stages, width, player.horizon)
    played, table = [], []
    for stage in stages:
        model = load_model(stage)
        episodes = [player.episode(model, stage.floor, maze, RUN) for maze in MAZES]
        played.append((stage, episodes))
        table.extend(clip_rows(stage, episodes))
        if not args.no_gifs:
            for maze, episode in zip(MAZES, episodes, strict=True):
                path = args.out_dir / stage.gif_name(maze)
                write_gif(gif_frames(stage, episode, font), path, args.frame_ms)
        touches = "; ".join(touch_label(episode) for episode in episodes)
        print(f"{stage.title} (floor {stage.floor}): {touches}", flush=True)

    with (args.out_dir / "clips.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    written = [args.out_dir / "clips.csv"]
    paper = [row for row in played if in_paper(row[0])]
    written += draw_full(played, player, args.out_dir)
    if paper:
        written += draw_paper(paper, player, args.out_dir)
    if not args.no_gifs:
        print(f"wrote {len(table)} GIFs to {args.out_dir}")
    for path in written:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()

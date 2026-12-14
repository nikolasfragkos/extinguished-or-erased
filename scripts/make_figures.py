"""Draws the paper's figures: six behavioural ones, and three of the networks (7-9).

Figures 1-6 read the five tables scripts/analyse.py report writes to runs/analysis/ and the runs'
own eval.csv files, and writes figN_<name>.pdf, .png (300 dpi) and .csv (every plotted
value) to runs/figures/paper/. Every mean, 95% interval and IQM comes from analyse.py's
bootstrap_ci and iqm over the rows the report uses, and the summary printed at the end
uses the report's format, so it can be compared with it line by line. The IQM is in the
CSVs and the summary only; the figures show the mean and its 95% interval.

Figures 7-9 read only what scripts/mechanism.py wrote to runs/analysis/mechanism/. Their
estimates are computed the same way, must equal that report's, and are printed with its
four decimals. They are exploratory (docs/notebook.md, D28 and D29).

Usage:
    env -u PYTHONPATH .venv/bin/python scripts/make_figures.py
    env -u PYTHONPATH .venv/bin/python scripts/make_figures.py --figures 1 3
    env -u PYTHONPATH .venv/bin/python scripts/make_figures.py --figures 7 8 9
"""

import argparse
import csv
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

os.environ["SDL_VIDEODRIVER"] = "dummy"
sys.dont_write_bytecode = True  # write nothing outside --out-dir
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import to_rgba
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox, blended_transform_factory

import analyse as an

from relapse.callbacks import EVAL_FILE
from relapse.env import colour_assignment
from relapse.train import load_experiment_config

# Style: one block for every figure

# Only TrueType outlines (.ttf) embed as TrueType with pdf.fonttype 42; a CFF .otf such
# as Nimbus Roman embeds as Type 0C, so such a font is passed over
SERIF = ("Times New Roman", "Times", "Nimbus Roman", "STIXGeneral", "DejaVu Serif")


def truetype_serif() -> str:
    """The first listed serif family with TrueType outlines."""
    for name in SERIF:
        files = [f.fname for f in font_manager.fontManager.ttflist if f.name == name]
        if any(path.lower().endswith(".ttf") for path in files):
            return name
    return SERIF[-1]


TEXT = "#222222"
RC = {
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.serif": [truetype_serif()],
    "mathtext.fontset": "stix",
    "font.size": 7,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "axes.titleweight": "normal",
    "axes.titlelocation": "left",
    "axes.titlepad": 4,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "legend.frameon": False,
    "legend.handletextpad": 0.3,
    "legend.borderaxespad": 0.2,
    "text.color": TEXT,
    "axes.labelcolor": TEXT,
    "axes.edgecolor": TEXT,
    "xtick.color": TEXT,
    "ytick.color": TEXT,
    "axes.linewidth": 0.6,
    "axes.grid": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.visible": False,
    "ytick.minor.visible": False,
    "lines.linewidth": 0.9,
    "lines.markeredgewidth": 0.5,
    "errorbar.capsize": 0,
}

OUT_DIR = an.RUNS_DIR / "figures" / "paper"
MECHANISM = "mechanism"  # folder under runs/analysis/ of the network analyses
TABLES = ("end_of_removal", "renewal", "resurgence", "reacquisition", "savings")
EXCLUDABLE = ("end_of_removal", "renewal", "resurgence")

# IEEEtran column widths in inches
ONE_COLUMN = 3.5
TWO_COLUMNS = 7.16

# name, colour, marker, filled (Okabe-Ito); the marker is a second cue besides colour
ARMS = {
    "abrupt": ("Abrupt", "#D55E00", "o", True),
    "dra": ("DRA", "#0072B2", "s", True),
    "gradual": ("Gradual", "#009E73", "^", True),
    "reverse": ("Reverse", "#E69F00", "v", True),
    "abrupt_b": ("Abrupt in B", "#CC79A7", "D", True),
    "no_removal": ("No removal", "#555555", "x", True),
    "xnaive": ("X-naive", "black", "o", False),
}
OUTCOME_STYLES = {  # resurgence curves: label, colour, line style, marker
    "X": ("X", "black", "-", "o"),
    "Y": ("Y", "#0072B2", "--", "s"),
    "N": ("N", "#888888", ":", "^"),
    "none": ("None", "#E69F00", "-.", "D"),
}
HEADSTART_ORDER = ("blue", "red", "green")
REACQUISITION_GROUPS = an.REACQUISITION_GROUPS  # abrupt, dra, gradual, reverse, xnaive

SEED_GREY = "#9A9A9A"  # per-seed marks where a figure has one arm per panel
ZERO_COLOUR = "#BBBBBB"
RULE_COLOUR = "#CCCCCC"
CRITERION_COLOUR = "#888888"
LEGEND_GREY = "#666666"
SEED_ALPHA = 0.55  # per-seed edges: the full arm colour at this alpha
# Two lines, so the entry fits inside a narrow panel
CAPPED_LABEL = "X-naive acquisition\ncapped at 8M steps"
UNITS = "(×10³)"

# Marks: seeds left of each category with a fixed jitter, the mean just right of them
JITTER_SEED = 0
JITTER = 0.08  # at most this share of the category spacing
SEED_SHIFT = -0.11
MEAN_SHIFT = 0.12
SEED_SIZE = 3
SEED_EDGE = 0.5
MEAN_SIZE = 4.5
INTERVAL_WIDTH = 0.9
SMALL_TEXT = 6.5
LABEL_WIDTH = 38  # the report's label column
GROUP_GAP = 1.0  # figure 2: extra space between tests
LAST_GAP = 1.6  # figure 2: more before the last test, whose long label needs room
# Figure 1: the two long labels sit further apart than the short test labels
PHASE_POSITIONS = (0.0, 1.8)
TEST_START, TEST_STEP = 3.3, 0.9
RESURGENCE_STEP = 1.3  # "Resurg." is wider than "Test"
# Figure 6: seed-number offsets in points, tried in order until one is free
LABEL_GAP = 3  # pixels kept clear around a placed seed number
LABEL_CANDIDATES = (
    (3, 1.5, "left", "bottom"),
    (0, 3.5, "center", "bottom"),
    (-3, 1.5, "right", "bottom"),
    (3, -1.5, "left", "top"),
    (0, -3.5, "center", "top"),
    (-3, -1.5, "right", "top"),
)

# Figures 7-9: stages without an arm of their own, as in ARMS, and what is plotted
STAGES = {
    "init": ("Untrained", "#BBBBBB", "o", False),
    "acquired": ("Acquired", "black", "o", True),
}
PROBE_STAGES = {  # figure 7: stage in the report, style key, line style, dodge
    "init": ("init", "--", -0.3),
    "acquired": ("acquired", "-", -0.1),
    "removal_abrupt": ("abrupt", "-", 0.1),
    "removal_no_removal": ("no_removal", "-", 0.3),
}
PROBE_LAYERS = {"conv1": "conv1", "conv2": "conv2", "conv3": "conv3", "fc512": "512"}
PROBE_PANELS = (  # probe, panel title, number of classes
    ("x_presence", "X presence", 2),
    ("n_presence", "N presence", 2),
    ("context", "Context (floor)", 3),
)
PRESENCE_Y = (0.46, 1.02)
CONTEXT_Y = (0.28, 1.03)
ABLATION_SIZES = (5, 26, 51)
# Figure 8: model in the report, style key, label; two lines each, so all align
ABLATION_GROUPS = {
    "removal_abrupt": ("abrupt", "Abrupt\n "),
    "removal_dra": ("dra", "DRA\n "),
    "removal_gradual": ("gradual", "Gradual\n "),
    "removal_reverse": ("reverse", "Reverse\n "),
    "removal_abrupt_b": ("abrupt_b", "Abrupt\nin B"),
    "acquired": ("acquired", "Acquired\n(control)"),
}
ABLATION_GAP = 0.7  # figure 8: extra space between groups
RELEARNING_SEED = 1
MAX_TEST_IMAGES = 4500  # most test images of one probe
RANDOM_SETS = 10

CSV_FIELDS = [
    "panel",
    "group",
    "x",
    "kind",
    "seed",
    "value",
    "n",
    "mean",
    "ci_low",
    "ci_high",
    "iqm",
    "mean_of_300",
    "censored",
]

Value = Fraction | int


# Inputs


def missing(path: Path) -> None:
    script = "mechanism.py" if path.parent.name == MECHANISM else "analyse.py"
    sys.exit(f"{path} is missing; run scripts/{script} report first")


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        missing(path)
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def flag(text: str) -> bool:
    return text == "True"


def load_tables(runs_dir: Path) -> dict[str, list[dict[str, str]]]:
    """The report's five tables, with excluded rows left out."""
    folder = Path(runs_dir) / "analysis"
    tables = {name: read_csv(folder / f"{name}.csv") for name in TABLES}
    for name in EXCLUDABLE:
        tables[name] = [r for r in tables[name] if not flag(r["excluded"])]
    return tables


def read_eval(folder: Path) -> list[dict[str, str]]:
    rows = read_csv(folder / EVAL_FILE)
    if not rows:
        missing(folder / EVAL_FILE)
    return rows


def net_fraction(row: dict[str, str], key: str = "net") -> Fraction:
    """A count of the probe episodes as an exact X-preference."""
    return Fraction(int(row[key]), int(row["episodes"]))


def counts(row: dict[str, str]) -> dict[str, int]:
    return {key: int(row[key]) for key in an.OUTCOMES}


def by_seed(rows: Sequence[dict[str, str]], **match: str) -> dict[int, dict[str, str]]:
    return {
        int(r["seed"]): r
        for r in rows
        if all(r[key] == value for key, value in match.items())
    }


def naive_met_criterion(runs_dir: Path, seed: int) -> bool:
    """Whether the seed's X-naive acquisition met its criterion, from its last row."""
    last = read_eval(an.acquisition_dir(runs_dir, seed, an.XNAIVE))[-1]
    return flag(last["criterion_met"])


# Estimates and outputs


@dataclass(frozen=True)
class Group:
    """One plotted group: its per-seed values and analyse.py's estimate of them."""

    label: str
    seeds: list[int]
    values: list[Value]
    counts: bool
    censored: list[bool]
    mean: float
    low: float
    high: float
    iqm: float

    @property
    def line(self) -> str:
        estimate = an._estimate(self.values, self.counts)
        return f"  {self.label:<{LABEL_WIDTH}} n={len(self.values):<2} {estimate}"


def make_group(
    label: str,
    values: dict[int, Value],
    counts_of_300: bool,
    censored: dict[int, bool] | None = None,
) -> Group:
    seeds = sorted(values)
    x = [values[s] for s in seeds]
    low, high = an.bootstrap_ci(x)
    return Group(
        label=label,
        seeds=seeds,
        values=x,
        counts=counts_of_300,
        censored=[bool(censored and censored.get(s)) for s in seeds],
        mean=float(sum(Fraction(v) for v in x) / len(x)),
        low=low,
        high=high,
        iqm=an.iqm(x),
    )


class NetworkGroup(Group):
    """A group of figures 7-9, printed with the four decimals of mechanism.py's report."""

    @property
    def line(self) -> str:
        return (
            f"  {self.label:<{LABEL_WIDTH}} n={len(self.values):<2} mean {self.mean:+.4f} "
            f"[{self.low:+.4f}, {self.high:+.4f}], IQM {self.iqm:+.4f}"
        )


def network_group(
    label: str, values: dict[int, Fraction], report: dict[str, str], prefix: str
) -> NetworkGroup:
    """The estimate of ``values``, which must equal the report's row."""
    group = make_group(label, values, False)
    for name, value in (
        ("mean", group.mean), ("ci_low", group.low), ("ci_high", group.high), ("iqm", group.iqm)
    ):
        if abs(value - float(report[f"{prefix}{name}"])) > 1e-9:
            sys.exit(f"{label}: {name} {value} differs from the report's")
    return NetworkGroup(**vars(group))


@dataclass
class Output:
    """A figure's CSV rows and the summary lines it prints, each group once."""

    name: str
    note: str = ""  # a comment on the CSV's first line
    rows: list[dict[str, Any]] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)
    printed: set[str] = field(default_factory=set)

    def seed(
        self, panel: str, group: str, x: Any, seed: int, value: Any, censored: Any = ""
    ) -> None:
        row = dict.fromkeys(CSV_FIELDS, "")
        row.update(
            panel=panel,
            group=group,
            x=x,
            kind="seed",
            seed=seed,
            value=float(value),
            censored=censored,
        )
        self.rows.append(row)

    def group(self, panel: str, group: str, x: Any, g: Group, seeds: bool = True) -> None:
        """The group's estimate row, its per-seed rows and its summary line."""
        if seeds:
            for s, v, c in zip(g.seeds, g.values, g.censored, strict=True):
                self.seed(panel, group, x, s, v, c)
        row = dict.fromkeys(CSV_FIELDS, "")
        row.update(
            panel=panel,
            group=group,
            x=x,
            kind="group",
            n=len(g.values),
            mean=g.mean,
            ci_low=g.low,
            ci_high=g.high,
            iqm=g.iqm,
            mean_of_300=g.mean * an.PROBE_EPISODES if g.counts else "",
        )
        self.rows.append(row)
        if g.label not in self.printed:
            self.printed.add(g.label)
            self.lines.append(g.line)


def write_csv(output: Output, path: Path) -> None:
    with path.open("w", newline="") as f:
        if output.note:
            f.write(f"# {output.note}\n")
        writer = csv.DictWriter(f, CSV_FIELDS)
        writer.writeheader()
        writer.writerows(output.rows)


# Marks


def faded(colour: str) -> tuple[float, float, float, float]:
    """``colour`` at SEED_ALPHA, for per-seed edges."""
    return to_rgba(colour, SEED_ALPHA)


def jitter(seeds: Sequence[int]) -> dict[int, float]:
    """A fixed horizontal offset per seed, the same in every figure."""
    rng = np.random.default_rng(JITTER_SEED)
    offsets = rng.uniform(-JITTER, JITTER, size=max(seeds) + 1)
    return {s: float(offsets[s]) for s in seeds}


def letter(ax: plt.Axes, text: str) -> None:
    """Panel label, such as (a) or (a) Abrupt, at the top left outside the axes."""
    ax.set_title(text, loc="left")


def zero_line(ax: plt.Axes) -> None:
    ax.axhline(0, color=ZERO_COLOUR, linewidth=0.5, zorder=1)


def rule(ax: plt.Axes, x: float) -> None:
    """A light vertical separator between categories."""
    ax.axvline(x, color=RULE_COLOUR, linewidth=0.5, zorder=0)


def criterion_line(ax: plt.Axes, y: float, label: bool) -> None:
    """The criterion as a dashed line, labelled at its right end when ``label``."""
    ax.axhline(y, color=CRITERION_COLOUR, linestyle="--", linewidth=0.6, zorder=1)
    if label:
        ax.text(
            1.0,
            y,
            "criterion",
            transform=blended_transform_factory(ax.transAxes, ax.transData),
            ha="right",
            va="bottom",
            fontsize=SMALL_TEXT,
        )


def seed_marks(
    ax: plt.Axes,
    x: float,
    g: Group,
    colour: Any,
    offsets: dict[int, float],
    scale: float = 1.0,
    squares: Sequence[int] = (),
) -> None:
    """Per-seed open circles left of ``x``; open squares for ``squares``, and an open
    upward triangle for a censored value."""
    for s, v, c in zip(g.seeds, g.values, g.censored, strict=True):
        marker = "^" if c else "s" if s in squares else "o"
        ax.plot(
            x + SEED_SHIFT + offsets[s],
            float(v) * scale,
            linestyle="none",
            marker=marker,
            markersize=SEED_SIZE,
            markerfacecolor="none",
            markeredgecolor=colour,
            markeredgewidth=SEED_EDGE,
            zorder=3,
        )


def mean_marks(ax: plt.Axes, x: float, g: Group, arm: str, scale: float = 1.0) -> None:
    """The mean as a filled marker with its 95% interval as a thin line, just right of
    the seeds."""
    _, colour, marker, _ = ARMS[arm]
    x = x + MEAN_SHIFT
    ax.vlines(x, g.low * scale, g.high * scale, colors=colour, linewidth=INTERVAL_WIDTH,
              zorder=4)
    ax.plot(x, g.mean * scale, linestyle="none", marker=marker, markersize=MEAN_SIZE,
            markerfacecolor=colour, markeredgecolor=colour, zorder=5)


def arm_handles(arms: Sequence[str]) -> list[Line2D]:
    handles = []
    for arm in arms:
        name, colour, marker, _ = ARMS[arm]
        handles.append(
            Line2D([], [], linestyle="none", marker=marker, markersize=MEAN_SIZE,
                   markerfacecolor=colour, markeredgecolor=colour, label=name)
        )
    return handles


def capped_handle(colour: str = LEGEND_GREY, label: str = CAPPED_LABEL) -> Line2D:
    """The legend entry for the capped X-naive baselines, drawn as open squares in
    every figure."""
    return Line2D([], [], linestyle="none", marker="s", markersize=SEED_SIZE + 0.5,
                  markerfacecolor="none", markeredgecolor=colour,
                  markeredgewidth=SEED_EDGE + 0.2, label=label)


def save(fig: plt.Figure, output: Output, out_dir: Path) -> list[Path]:
    pdf, png, table = (out_dir / f"{output.name}.{ext}" for ext in ("pdf", "png", "csv"))
    fig.savefig(pdf, metadata={"CreationDate": None})
    fig.savefig(png, dpi=300)
    plt.close(fig)
    write_csv(output, table)
    return [pdf, png, table]


# Figure 1: X-preference through the phases


PHASE_Y = (-0.05, 0.9)


def acquired_values(runs_dir: Path, seeds: Sequence[int]) -> dict[int, Fraction]:
    """X-preference at the last row of each seed's main acquisition."""
    values = {}
    for s in seeds:
        rows = read_eval(an.acquisition_dir(runs_dir, s, an.ACQUIRED))
        values[s] = an.probe_from_counts(rows[-1]).x_pref
    return values


def check_removed(runs_dir: Path, tables: dict[str, list[dict[str, str]]]) -> str:
    """Each end-of-removal row equals its removal's last eval.csv row, and renewal.csv's
    end values equal end_of_removal.csv."""
    end = {(int(r["seed"]), r["group"]): r for r in tables["end_of_removal"]}
    for (s, group), row in end.items():
        last = read_eval(an.main_dir(runs_dir, s, group, "removal"))[-1]
        if counts(last) != counts(row) or int(last["steps"]) != int(row["steps"]):
            sys.exit(f"seed {s} {group}: end_of_removal.csv differs from its eval.csv")
    for r in tables["renewal"]:
        e = end.get((int(r["seed"]), r["group"]))
        if e is None or int(r["end_net"]) != int(e["net"]):
            sys.exit(f"seed {r['seed']} {r['group']}: renewal.csv end_net differs")
    return (
        f"  check: the Removed values of {len(end)} removals equal end_of_removal.csv "
        "and their eval.csv rows exactly"
    )


def phase_stages(
    tables: dict[str, list[dict[str, str]]], arm: str, acquired: Group
) -> list[tuple[str, str, str, Group]]:
    """(CSV name, tick label, floor, group) for each stage of one arm's panel."""
    end, renewal = tables["end_of_removal"], tables["renewal"]
    arm_end = by_seed(end, group=arm)
    removal_floor = next(iter(arm_end.values()))["floor"]
    floor_a = an.ACQUISITION_FLOOR
    stages = [(f"Acquired ({floor_a})", f"Acquired\n{floor_a}", floor_a, acquired)]
    removed = make_group(
        f"end of removal, {arm}", {s: net_fraction(r) for s, r in arm_end.items()}, True
    )
    stages.append(
        (f"Removed ({removal_floor})", f"Removed\n{removal_floor}", removal_floor, removed)
    )
    for floor in an.RENEWAL_FLOORS[arm]:
        test = an.context_name(removal_floor, floor)
        rows = by_seed(renewal, group=arm, floor=floor)
        group = make_group(
            f"X-preference {test}, {arm}", {s: net_fraction(r) for s, r in rows.items()}, True
        )
        stages.append((f"{test} ({floor})", f"Test\n{floor}", floor, group))
    if arm == an.RESURGENCE_ARM:
        rows = by_seed(tables["resurgence"])
        group = make_group(
            f"X-preference resurgence 10k, {arm}",
            {s: net_fraction(r) for s, r in rows.items()},
            True,
        )
        stages.append((f"Resurgence 10k ({floor_a})", "Resurg.\n10k", floor_a, group))
    return stages


def stage_positions(stages: Sequence[tuple]) -> list[float]:
    """x positions of acquired, removed, the tests and, for DRA, resurgence."""
    xs = list(PHASE_POSITIONS)
    for name, *_ in stages[2:]:
        if len(xs) == len(PHASE_POSITIONS):
            xs.append(TEST_START)
        else:
            step = RESURGENCE_STEP if name.startswith("Resurgence") else TEST_STEP
            xs.append(xs[-1] + step)
    return xs


def figure_phases(runs_dir: Path, tables: dict[str, list[dict[str, str]]]) -> tuple:
    output = Output("fig1_phases")
    end, renewal = tables["end_of_removal"], tables["renewal"]
    seeds = sorted({int(r["seed"]) for r in end})
    acquired = make_group(
        "acquired (A), main", acquired_values(runs_dir, seeds), counts_of_300=True
    )
    control = an.CONTROL
    reference = {
        an.ACQUISITION_FLOOR: make_group(
            f"end of removal, {control}",
            {s: net_fraction(r) for s, r in by_seed(end, group=control).items()},
            True,
        )
    }
    for floor in an.RENEWAL_FLOORS[control]:
        if floor == an.ACQUISITION_FLOOR:
            continue
        rows = by_seed(renewal, group=control, floor=floor)
        test = next(iter(rows.values()))["test"]
        reference[floor] = make_group(
            f"X-preference {test}, {control}",
            {s: net_fraction(r) for s, r in rows.items()},
            True,
        )
    panels = [(arm, phase_stages(tables, arm, acquired)) for arm in an.REMOVAL_ARMS]
    offsets = jitter(seeds)
    _, ref_colour, ref_marker, _ = ARMS[control]

    fig, axes = plt.subplots(
        1,
        len(panels),
        figsize=(TWO_COLUMNS, 2.5),  # 0.2 in more for the legend row
        sharey=True,
        layout="constrained",
        width_ratios=[stage_positions(stages)[-1] + 1 for _, stages in panels],
    )
    for i, (ax, (arm, stages)) in enumerate(zip(axes, panels, strict=True)):
        panel = chr(ord("a") + i)
        zero_line(ax)
        xs = stage_positions(stages)
        rule(ax, (xs[1] + xs[2]) / 2)  # the tests evaluate the removed model, untrained
        # Only acquisition to removal is a change over training time, so only it is joined
        start, removed = stages[0][3], stages[1][3]
        for s in seeds:
            if s in start.seeds and s in removed.seeds:
                x0 = SEED_SHIFT + offsets[s]
                ax.plot(
                    [xs[0] + x0, xs[1] + x0],
                    [float(start.values[start.seeds.index(s)]),
                     float(removed.values[removed.seeds.index(s)])],
                    color=SEED_GREY, linewidth=0.4, alpha=0.7, zorder=2,
                )
        for j, (x, (name, _, floor, g)) in enumerate(zip(xs, stages, strict=True)):
            output.group(panel, arm, name, g)
            seed_marks(ax, x, g, SEED_GREY, offsets)
            mean_marks(ax, x, g, arm)
            if j > 0 and floor in reference:
                ref = reference[floor]
                ax.plot(x + MEAN_SHIFT, ref.mean, linestyle="none", marker=ref_marker,
                        markersize=MEAN_SIZE - 0.5, markeredgecolor=ref_colour,
                        markeredgewidth=0.7, zorder=4)
                output.group(panel, control, name, ref, seeds=False)
        ax.set_xticks(xs, [tick for _, tick, _, _ in stages])
        ax.set_xlim(xs[0] - 0.5, xs[-1] + 0.5)
        ax.set_ylim(*PHASE_Y)
        letter(ax, f"({panel}) {ARMS[arm][0]}")
    first = axes[0]
    tests = stage_positions(panels[0][1])[2:]
    first.text((tests[0] + tests[-1]) / 2, PHASE_Y[1], "no training", ha="center", va="top",
               fontsize=SMALL_TEXT)
    seed = Line2D([], [], linestyle="none", marker="o", markersize=SEED_SIZE,
                  markerfacecolor="none", markeredgecolor=SEED_GREY,
                  markeredgewidth=SEED_EDGE)
    interval = Line2D([], [], linestyle="none", marker="|", markersize=MEAN_SIZE + 3,
                      markeredgewidth=INTERVAL_WIDTH, color=TEXT)
    mean = Line2D([], [], linestyle="none", marker="o", markersize=MEAN_SIZE, color=TEXT)
    no_removal = Line2D([], [], linestyle="none", marker=ref_marker,
                        markersize=MEAN_SIZE - 0.5, markeredgecolor=ref_colour,
                        markeredgewidth=0.7)
    fig.legend(
        [seed, (interval, mean), no_removal],
        ["Seed", "Mean and 95% CI", "No removal, same floor"],
        handler_map={tuple: HandlerTuple(ndivide=1)},  # the CI line through the mean
        loc="outside upper right",
        ncol=3,
        handlelength=1.0,
        columnspacing=1.2,
    )
    first.set_ylabel("X-preference")
    output.lines.append(check_removed(runs_dir, tables))
    return fig, output


# Figure 2: relapse scores


def figure_relapse(runs_dir: Path, tables: dict[str, list[dict[str, str]]]) -> tuple:
    output = Output("fig2_relapse")
    renewal = tables["renewal"]
    blocks: list[tuple[str, list[tuple[str, Group]]]] = []
    for floor in an.RENEWAL_FLOORS["abrupt"]:
        test = an.context_name(an.ACQUISITION_FLOOR, floor)
        items = []
        for arm in an.ARMS_IN_A:
            rows = by_seed(renewal, group=arm, floor=floor)
            scores = {s: net_fraction(r, "score_net") for s, r in rows.items()}
            items.append((arm, make_group(f"renewal {test}, {arm}", scores, True)))
        blocks.append((test, items))
    for floor in an.RENEWAL_FLOORS["abrupt_b"]:
        rows = by_seed(renewal, group="abrupt_b", floor=floor)
        test = next(iter(rows.values()))["test"]
        group = make_group(
            f"renewal {test}, abrupt_b",
            {s: net_fraction(r, "score_net") for s, r in rows.items()},
            True,
        )
        blocks.append((test, [("abrupt_b", group)]))
    rows = by_seed(tables["resurgence"])
    resurgence = make_group(
        "resurgence, dra", {s: net_fraction(r, "score_net") for s, r in rows.items()}, True
    )
    blocks.append(("Resurgence", [(an.RESURGENCE_ARM, resurgence)]))
    marked = {("AAB", "abrupt"): "P1", ("Resurgence", an.RESURGENCE_ARM): "P2"}

    fig, ax = plt.subplots(figsize=(ONE_COLUMN, 2.6), layout="constrained")
    zero_line(ax)
    offsets = jitter(sorted({s for _, items in blocks for _, g in items for s in g.seeds}))
    x, centres = 0.0, []
    for i, (test, items) in enumerate(blocks):
        start = x
        for arm, g in items:
            seed_marks(ax, x, g, faded(ARMS[arm][1]), offsets)
            mean_marks(ax, x, g, arm)
            output.group("a", arm, test, g)
            if (test, arm) in marked:
                top = max(max(float(v) for v in g.values), g.high)
                ax.annotate(marked[(test, arm)], (x + SEED_SHIFT, top), xytext=(0, 3),
                            textcoords="offset points", ha="center", va="bottom")
            x += 1.0
        centres.append((start + x - 1.0) / 2)
        x += LAST_GAP if i == len(blocks) - 2 else GROUP_GAP
    ax.set_xticks(centres, [test for test, _ in blocks])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.6, x - GROUP_GAP - 0.4)
    ax.set_ylabel("Relapse score (change in X-preference)")
    fig.legend(
        handles=arm_handles(["abrupt", "dra", "gradual", "reverse", "abrupt_b"]),
        loc="outside upper center",
        ncol=5,
        handletextpad=0.1,
        columnspacing=0.8,
    )
    return fig, output


# Figure 3: reacquisition time and savings


def category_axis(ax: plt.Axes, groups: Sequence[tuple[str, Group]],
                  positions: Sequence[float]) -> None:
    ax.set_xticks(positions, [ARMS[arm][0] for arm, _ in groups])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(positions[0] - 0.5, positions[-1] + 0.5)


def figure_reacquisition(runs_dir: Path, tables: dict[str, list[dict[str, str]]]) -> tuple:
    output = Output("fig3_reacquisition")
    t_groups = []
    for group in REACQUISITION_GROUPS:
        rows = by_seed(tables["reacquisition"], group=group)
        censored = {s: flag(r["censored"]) for s, r in rows.items()}
        g = make_group(
            f"reacquisition T, {group} ({sum(censored.values())} censored)",
            {s: int(r["T"]) for s, r in rows.items()},
            False,
            censored,
        )
        t_groups.append((group, g))
        output.group("a", group, "T", g)
    s_groups = []
    for arm in an.SAVINGS_ARMS:
        rows = by_seed(tables["savings"], group=arm)
        values = {}
        for s, r in rows.items():
            values[s] = 1 - Fraction(int(r["T"]), int(r["T_xnaive"]))
            if abs(float(values[s]) - float(r["savings"])) > 1e-9:
                sys.exit(f"seed {s} {arm}: savings.csv S differs from 1 - T / T(X-naive)")
        censored = {
            s: flag(r["censored"]) or flag(r["censored_xnaive"]) for s, r in rows.items()
        }
        g = make_group(f"savings, {arm}", values, False, censored)
        s_groups.append((arm, g))
        output.group("b", arm, "S", g)
    savings_seeds = sorted({s for _, g in s_groups for s in g.seeds})
    capped = [s for s in savings_seeds if not naive_met_criterion(runs_dir, s)]

    fig, (ax_t, ax_s) = plt.subplots(
        1, 2, figsize=(TWO_COLUMNS, 2.4), layout="constrained", width_ratios=[5, 4]
    )
    offsets = jitter(sorted({s for _, g in t_groups + s_groups for s in g.seeds}))
    positions = list(range(len(t_groups)))
    for x, (group, g) in zip(positions, t_groups, strict=True):
        seed_marks(ax_t, x, g, faded(ARMS[group][1]), offsets, scale=1e-3)
        mean_marks(ax_t, x, g, group, scale=1e-3)
    rule(ax_t, positions[-1] - 0.5)  # the X-naive baseline apart from the four arms
    category_axis(ax_t, t_groups, positions)
    ax_t.set_ylabel(f"Steps to criterion {UNITS}")
    ax_t.set_ylim(bottom=-30)  # a T of 0 sits fully above the axis
    letter(ax_t, "(a)")

    zero_line(ax_s)
    positions = list(range(len(s_groups)))
    for x, (arm, g) in zip(positions, s_groups, strict=True):
        seed_marks(ax_s, x, g, faded(ARMS[arm][1]), offsets, squares=capped)
        mean_marks(ax_s, x, g, arm)
    category_axis(ax_s, s_groups, positions)
    ax_s.set_ylabel("Savings S")
    ax_s.legend(handles=[capped_handle()], loc="lower right")
    letter(ax_s, "(b)")
    return fig, output


# Figure 4: the resurgence curves


def spread(ys: Sequence[float], gap: float) -> list[float]:
    """Label heights moved apart by at least ``gap``, keeping their order."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    out = list(ys)
    for prev, cur in zip(order, order[1:], strict=False):
        out[cur] = max(out[cur], out[prev] + gap)
    return out


def counts_total(row: dict[str, str]) -> int:
    return sum(counts(row).values())


def figure_resurgence(runs_dir: Path, tables: dict[str, list[dict[str, str]]]) -> tuple:
    output = Output("fig4_resurgence")
    arm = an.RESURGENCE_ARM
    seeds = sorted(by_seed(tables["resurgence"]))
    curves = {s: read_eval(an.main_dir(runs_dir, s, arm, "resurgence")) for s in seeds}
    steps = [int(r["steps"]) for r in curves[seeds[0]]]
    for s in seeds:
        if [int(r["steps"]) for r in curves[s]] != steps:
            sys.exit(f"seed {s}: resurgence evaluations fall on other steps than seed {seeds[0]}")
    k = np.array(steps) / 1000

    fig, ax = plt.subplots(figsize=(ONE_COLUMN, 2.4), layout="constrained")
    ends = []
    for outcome, (name, colour, linestyle, marker) in OUTCOME_STYLES.items():
        groups = []
        for i, step in enumerate(steps):
            values = {
                s: Fraction(int(curves[s][i][outcome]), counts_total(curves[s][i])) for s in seeds
            }
            g = make_group(f"resurgence p_{outcome.lower()}, {step}", values, False)
            groups.append(g)
            output.group("a", f"p_{outcome.lower()}", step, g)
        means = [g.mean for g in groups]
        ax.fill_between(k, [g.low for g in groups], [g.high for g in groups], color=colour,
                        alpha=0.15, linewidth=0, zorder=2)
        ax.plot(k, means, color=colour, linestyle=linestyle, marker=marker, markersize=2.5,
                markeredgewidth=0, zorder=4)
        ends.append((name, colour, linestyle, means[-1]))
    heights = spread([y for *_, y in ends], 0.07)
    for (name, colour, linestyle, _), y in zip(ends, heights, strict=True):
        ax.plot([k[-1] + 5, k[-1] + 15], [y, y], color=colour, linestyle=linestyle,
                clip_on=False, zorder=4)
        ax.text(k[-1] + 17, y, name, va="center", ha="left")
    p2 = an.RESURGENCE_STEPS / 1000
    ax.axvline(p2, color=CRITERION_COLOUR, linestyle=":", linewidth=0.6, zorder=1)
    ax.text(p2, 1.0, "P2", ha="center", va="bottom", clip_on=False)
    ax.set_xlim(-3, k[-1] + 3)
    ax.set_xticks(np.arange(0, k[-1] + 1, 20))
    ax.set_ylim(0, 1)
    ax.set_xlabel(f"Steps without reward {UNITS}")
    ax.set_ylabel("Share of probe episodes (first touch)")
    return fig, output


# Figure 5: reacquisition curves


def check_row0(runs_dir: Path, tables: dict[str, list[dict[str, str]]]) -> str:
    """Each arm's reacquisition row 0 equals its end of removal."""
    checked = 0
    for r in tables["end_of_removal"]:
        if r["group"] not in an.ARMS_IN_A:
            continue
        rows = read_eval(an.main_dir(runs_dir, int(r["seed"]), r["group"], "reacquisition"))
        if counts(rows[0]) != counts(r):
            sys.exit(f"seed {r['seed']} {r['group']}: reacquisition row 0 differs from its end of removal")
        checked += 1
    return f"  check: row 0 of {checked} arm reacquisitions equals their end of removal exactly"


def figure_reacq_curves(
    runs_dir: Path, tables: dict[str, list[dict[str, str]]], criterion: Fraction
) -> tuple:
    output = Output("fig5_reacq_curves")
    fig, axes = plt.subplots(
        1, len(REACQUISITION_GROUPS), figsize=(TWO_COLUMNS, 2.0), sharex=True, sharey=True,
        layout="constrained",
    )
    for i, (ax, group) in enumerate(zip(axes, REACQUISITION_GROUPS, strict=True)):
        panel = chr(ord("a") + i)
        _, colour, marker, filled = ARMS[group]
        capped = []
        zero_line(ax)
        criterion_line(ax, float(criterion), label=i == 0)  # its runs end early
        for s in sorted(by_seed(tables["reacquisition"], group=group)):
            rows = read_eval(an.main_dir(runs_dir, s, group, "reacquisition"))
            k = [int(r["steps"]) / 1000 for r in rows]
            ys = [an.probe_from_counts(r).x_pref for r in rows]
            for r, y in zip(rows, ys, strict=True):
                output.seed(panel, group, int(r["steps"]), s, y)
            ax.plot(k, [float(y) for y in ys], color=colour, alpha=0.7, linewidth=0.7, zorder=3)
            if group == an.XNAIVE and not naive_met_criterion(runs_dir, s):
                capped.append(s)
            ax.plot(k[-1], float(ys[-1]), linestyle="none",
                    marker="s" if s in capped else marker, markersize=3,
                    markerfacecolor=colour if filled else "white", markeredgecolor=colour,
                    markeredgewidth=0.6, zorder=4)
        if capped:
            ax.legend(handles=[capped_handle(colour)], loc="lower right", borderaxespad=0.3)
        ax.set_ylim(*PHASE_Y)
        letter(ax, f"({panel}) {ARMS[group][0]}")
    axes[0].set_ylabel("X-preference")
    fig.supxlabel(f"Reacquisition steps {UNITS}", fontsize=8)
    output.lines.append(check_row0(runs_dir, tables))
    return fig, output


# Figure 6: the X-naive head start


def label_seeds(fig: plt.Figure, labelled: Sequence[tuple[plt.Axes, dict]]) -> None:
    """Seed numbers beside their points, each at the first offset in LABEL_CANDIDATES
    that touches no marker, no horizontal reference line, no text already in the axes
    and no other seed number (kept LABEL_GAP pixels apart, so no two read as one).

    The layout is drawn and then frozen, so the positions checked are the final ones.
    """
    fig.canvas.draw()
    fig.set_layout_engine("none")
    renderer = fig.canvas.get_renderer()

    def clear(box: Any, taken: list[Any], frame: Any) -> bool:
        inside = frame.x0 <= box.x0 and box.x1 <= frame.x1 and frame.y0 <= box.y0
        return inside and box.y1 <= frame.y1 and not any(box.overlaps(t) for t in taken)

    for ax, points in labelled:
        taken = [t.get_window_extent(renderer) for t in ax.texts]
        if ax.get_legend() is not None:
            taken.append(ax.get_legend().get_window_extent(renderer))
        for line in ax.get_lines():
            shown = line.get_transform().transform(line.get_xydata())
            if line.get_marker() in (None, "", "None", " "):
                if len(shown) == 2 and shown[0][1] == shown[1][1]:  # a reference line
                    (x0, y), (x1, _) = shown
                    taken.append(Bbox([[min(x0, x1), y - 1], [max(x0, x1), y + 1]]))
                continue
            half = line.get_markersize() * fig.dpi / 72 / 2 + 0.5
            for px, py in shown:
                taken.append(Bbox([[px - half, py - half], [px + half, py + half]]))
        frame = ax.get_window_extent(renderer)
        for s, (x, y) in sorted(points.items()):
            for dx, dy, ha, va in LABEL_CANDIDATES:
                text = ax.annotate(str(s), (x, y), xytext=(dx, dy), textcoords="offset points",
                                   ha=ha, va=va, fontsize=SMALL_TEXT)
                box = text.get_window_extent(renderer)
                if clear(box, taken, frame):
                    taken.append(Bbox.from_extents(box.x0 - LABEL_GAP, box.y0 - LABEL_GAP,
                                                   box.x1 + LABEL_GAP, box.y1 + LABEL_GAP))
                    break
                text.remove()
            else:
                sys.exit(f"seed {s}: no free place for its label in {fig.get_label()}")


def figure_headstart(
    runs_dir: Path, tables: dict[str, list[dict[str, str]]], criterion: Fraction
) -> tuple:
    output = Output("fig6_headstart")
    rows = by_seed(tables["reacquisition"], group=an.XNAIVE)
    seeds = sorted(rows)
    net, colour = {}, {}
    for s in seeds:
        first = read_eval(an.main_dir(runs_dir, s, an.XNAIVE, "reacquisition"))[0]
        net[s] = an.probe_from_counts(first).net
        colour[s] = colour_assignment(s)["X"]
    offsets = jitter(seeds)
    capped = {s: not naive_met_criterion(runs_dir, s) for s in seeds}

    def point(ax: plt.Axes, x: float, y: float, s: int) -> None:
        ax.plot(x, y, linestyle="none", marker="s" if capped[s] else "o", markersize=3.2,
                color="black", markerfacecolor="none" if capped[s] else "black",
                markeredgewidth=0.6, zorder=3)

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(ONE_COLUMN, 2.2), layout="constrained")
    zero_line(ax_a)
    criterion_line(ax_a, float(criterion * an.PROBE_EPISODES), label=True)
    points_a, points_b = {}, {}
    for s in seeds:
        x = HEADSTART_ORDER.index(colour[s]) + offsets[s] * 2
        point(ax_a, x, net[s], s)
        points_a[s] = (x, net[s])
        output.seed("a", an.XNAIVE, colour[s], s, net[s])
    ax_a.set_xticks(range(len(HEADSTART_ORDER)), HEADSTART_ORDER)
    ax_a.set_xlim(-0.5, len(HEADSTART_ORDER) - 0.4)
    ax_a.set_ylim(top=max(net.values()) * 1.12)  # room for the top label
    ax_a.tick_params(axis="x", length=0)
    ax_a.set_xlabel("Colour of X")
    # Two lines: on one, the label is taller than the axes
    ax_a.set_ylabel("Head start,\nX-first − N-first (of 300)")
    letter(ax_a, "(a)")
    for s in seeds:
        t = int(rows[s]["T"]) / 1000
        point(ax_b, net[s], t, s)
        points_b[s] = (net[s], t)
        output.seed("b", an.XNAIVE, net[s], s, int(rows[s]["T"]), flag(rows[s]["censored"]))
    ax_b.set_xlabel("Head start (of 300)")
    ax_b.set_ylabel(f"T(X-naive), steps {UNITS}")
    ax_b.set_ylim(0, max(t for _, t in points_b.values()) * 1.15)  # room for the top label
    letter(ax_b, "(b)")
    # Above the panels, so the legend's square is not read as a data point
    fig.legend(handles=[capped_handle("black", CAPPED_LABEL.replace("\n", " "))],
               loc="outside upper right", handletextpad=0.1)
    label_seeds(fig, [(ax_a, points_a), (ax_b, points_b)])
    return fig, output


# Figures 7-9: the networks


def style(key: str) -> tuple[str, str, str, bool]:
    """Name, colour, marker and fill of an arm or a stage."""
    return STAGES[key] if key in STAGES else ARMS[key]


def network_marks(
    ax: plt.Axes, x: float, g: Group, key: str, shift: float, offsets: dict[int, float]
) -> None:
    """Faint open circles per seed left of ``x`` and the mean with its 95% interval
    right of it, each ``shift`` away."""
    _, colour, marker, filled = style(key)
    ax.plot([x - shift + offsets[s] for s in g.seeds], [float(v) for v in g.values],
            linestyle="none", marker="o", markersize=SEED_SIZE - 0.5, markerfacecolor="none",
            markeredgecolor=faded(colour), markeredgewidth=SEED_EDGE, zorder=3)
    ax.vlines(x + shift, g.low, g.high, colors=colour, linewidth=INTERVAL_WIDTH, zorder=4)
    ax.plot(x + shift, g.mean, linestyle="none", marker=marker, markersize=MEAN_SIZE - 0.5,
            markerfacecolor=colour if filled else "white", markeredgecolor=colour,
            markeredgewidth=0.8, zorder=5)


def exact(text: str, largest: int) -> Fraction:
    """The fraction of at most ``largest`` parts that a CSV value stands for."""
    value = Fraction(text).limit_denominator(largest)
    if abs(float(value) - float(text)) > 1e-12:
        sys.exit(f"{text} is not a fraction of at most {largest} parts")
    return value


def figure_probes(runs_dir: Path, tables: dict[str, list[dict[str, str]]]) -> tuple:
    output = Output("fig7_probes_by_layer")
    report = {(r["stage"], r["layer"], r["probe"]): r for r in tables["probes_summary"]}
    seeds = sorted({int(r["seed"]) for r in tables["probes"]})
    offsets = {s: offset / 4 for s, offset in jitter(seeds).items()}  # four stages per layer

    fig, axes = plt.subplots(
        1, len(PROBE_PANELS), figsize=(TWO_COLUMNS, 2.4), layout="constrained"
    )
    for i, (ax, (probe, title, classes)) in enumerate(zip(axes, PROBE_PANELS, strict=True)):
        panel = chr(ord("a") + i)
        ax.axhline(1 / classes, color=CRITERION_COLOUR, linestyle=":", linewidth=0.6, zorder=1)
        # At the left, where every stage reads well above chance
        ax.text(-0.45, 1 / classes, "chance", ha="left", va="bottom", fontsize=SMALL_TEXT)
        for stage, (key, linestyle, dodge) in PROBE_STAGES.items():
            xs, means = [], []
            for x, layer in enumerate(PROBE_LAYERS):
                rows = by_seed(tables["probes"], stage=stage, layer=layer, probe=probe)
                values = {s: exact(r["test_acc"], MAX_TEST_IMAGES) for s, r in rows.items()}
                g = network_group(f"{probe}, {layer}, {stage}", values,
                                  report[stage, layer, probe], "acc_")
                output.group(panel, stage, layer, g)
                network_marks(ax, x + dodge, g, key, 0.035, offsets)
                xs.append(x + dodge + 0.035)
                means.append(g.mean)
            ax.plot(xs, means, color=style(key)[1], linestyle=linestyle, linewidth=0.8, zorder=2)
        ax.set_xticks(range(len(PROBE_LAYERS)), PROBE_LAYERS.values())
        ax.set_xlim(-0.5, len(PROBE_LAYERS) - 0.5)
        ax.set_ylim(*(PRESENCE_Y if classes == 2 else CONTEXT_Y))
        ax.set_xlabel("Layer")
        letter(ax, f"({panel}) {title}")
    axes[0].set_ylabel("Probe test accuracy")
    handles = []
    for key, linestyle, _ in PROBE_STAGES.values():
        name, colour, marker, filled = style(key)
        handles.append(
            Line2D([], [], color=colour, linestyle=linestyle, linewidth=0.8, marker=marker,
                   markersize=MEAN_SIZE - 0.5, markerfacecolor=colour if filled else "white",
                   markeredgecolor=colour, markeredgewidth=0.8, label=name)
        )
    fig.legend(handles=handles, loc="outside upper center", ncol=len(handles), handlelength=2.6,
               columnspacing=1.8)
    return fig, output


def figure_ablation(runs_dir: Path, tables: dict[str, list[dict[str, str]]]) -> tuple:
    output = Output("fig8_ablation")
    report = {(r["model"], int(r["size"])): r for r in tables["ablation"]}
    offsets = jitter(sorted({int(r["seed"]) for r in tables["ablation_by_seed"]}))

    fig, ax = plt.subplots(figsize=(ONE_COLUMN, 2.7), layout="constrained")
    zero_line(ax)
    x, ticks, centres = 0.0, [], []
    for model, (key, _) in ABLATION_GROUPS.items():
        if model == "acquired":
            rule(ax, x - (1 + ABLATION_GAP) / 2)
        start = x
        for size in ABLATION_SIZES:
            rows = by_seed(tables["ablation_by_seed"], model=model, size=str(size))
            values = {
                s: exact(r["targeted_minus_random"], an.PROBE_EPISODES * RANDOM_SETS)
                for s, r in rows.items()
            }
            g = network_group(f"ablation, {model}, {size} units", values,
                              report[model, size], "targeted_minus_random_")
            output.group("a", model, size, g)
            network_marks(ax, x, g, key, 0.2, offsets)
            ticks.append(x)
            x += 1.0
        centres.append((start + x - 1.0) / 2)
        x += ABLATION_GAP
    ax.set_xticks(ticks, [str(size) for size in ABLATION_SIZES] * len(ABLATION_GROUPS))
    ax.tick_params(axis="x", length=0, labelsize=SMALL_TEXT - 0.5, pad=2)
    for centre, (_, label) in zip(centres, ABLATION_GROUPS.values(), strict=True):
        ax.annotate(label, (centre, 0), xycoords=("data", "axes fraction"), xytext=(0, -11),
                    textcoords="offset points", ha="center", va="top", fontsize=7)
    ax.set_xlim(-0.7, x - ABLATION_GAP - 0.3)
    ax.set_xlabel("Units zeroed, by arm", labelpad=28)
    ax.set_ylabel("Targeted − random change in X-preference")
    episodes = ax.secondary_yaxis(
        "right", functions=(lambda y: y * an.PROBE_EPISODES, lambda y: y / an.PROBE_EPISODES)
    )
    episodes.set_ylabel(f"Episodes of {an.PROBE_EPISODES}")
    episodes.spines["right"].set_visible(True)
    return fig, output


def figure_relearning(
    runs_dir: Path, tables: dict[str, list[dict[str, str]]], criterion: Fraction
) -> tuple:
    output = Output(
        "fig9_relearning_seed1",
        note=f"Seed {RELEARNING_SEED} only (D29): descriptive, no interval and no test",
    )
    fig, axes = plt.subplots(
        2, 1, figsize=(ONE_COLUMN, 3.3), sharex=True, layout="constrained"
    )
    criterion_line(axes[0], float(criterion), label=False)
    zero_line(axes[1])
    for ax, panel, column, label in (
        (axes[0], "a", "x_preference", "X-preference"),
        (axes[1], "b", "cosine_with_acquired", "Cosine with the\nacquired X response"),
    ):
        for arm in an.ARMS_IN_A:
            _, colour, marker, _ = ARMS[arm]
            rows = [r for r in tables["relearning_seed1"] if r["arm"] == arm]
            steps = [int(r["steps"]) for r in rows]
            ys = [float(r[column]) for r in rows]
            for step, y in zip(steps, ys, strict=True):
                output.seed(panel, arm, step, RELEARNING_SEED, y)
            ax.plot([s / 1000 for s in steps], ys, color=colour, marker=marker, markersize=3,
                    markeredgewidth=0, zorder=3)
            values = ", ".join(f"{s:,}: {y:+.4f}" for s, y in zip(steps, ys, strict=True))
            output.lines.append(f"  {column}, {arm} (one seed): {values}")
        ax.set_ylabel(label)
        letter(ax, f"({panel})")
    axes[0].set_ylim(*PHASE_Y)
    axes[1].set_ylim(-0.2, 1.05)
    axes[1].set_xlabel(f"Reacquisition steps {UNITS}")
    # Labelled beside the curves' end, where no arm is above the line
    axes[0].text(0, float(criterion), "criterion", ha="left", va="bottom", fontsize=SMALL_TEXT)
    fig.legend(handles=arm_handles(an.ARMS_IN_A), loc="outside upper center", ncol=4,
               handletextpad=0.1, columnspacing=1.2)
    return fig, output


def load_network_tables(runs_dir: Path) -> dict[str, list[dict[str, str]]]:
    """The tables of mechanism.py that figures 7-9 read; ``probes`` joins the seeds'."""
    folder = Path(runs_dir) / "analysis" / MECHANISM
    names = ("probes_summary", "ablation", "ablation_by_seed", "relearning_seed1")
    tables = {name: read_csv(folder / f"{name}.csv") for name in names}
    seeds = load_experiment_config(an.MAIN_EXPERIMENT)["seeds"]
    tables["probes"] = [
        row for seed in seeds for row in read_csv(folder / f"probes_seed{seed}.csv")
    ]
    return tables


# Command line


FIGURES = {
    1: figure_phases,
    2: figure_relapse,
    3: figure_reacquisition,
    4: figure_resurgence,
    5: figure_reacq_curves,
    6: figure_headstart,
    7: figure_probes,
    8: figure_ablation,
    9: figure_relearning,
}
NEEDS_CRITERION = (5, 6, 9)
NETWORK_FIGURES = (7, 8, 9)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-dir", type=Path, default=an.RUNS_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument(
        "--figures", type=int, nargs="+", choices=sorted(FIGURES), default=sorted(FIGURES)
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    plt.rcParams.update(RC)
    behaviour = networks = {}
    if set(args.figures) - set(NETWORK_FIGURES):
        behaviour = load_tables(args.runs_dir)
    if set(args.figures) & set(NETWORK_FIGURES):
        networks = load_network_tables(args.runs_dir)
    exp = load_experiment_config(an.MAIN_EXPERIMENT)
    criterion = Fraction(str(exp["criterion"]["x_preference"]))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for number in sorted(set(args.figures)):
        draw = FIGURES[number]
        tables = networks if number in NETWORK_FIGURES else behaviour
        if number in NEEDS_CRITERION:
            fig, output = draw(args.runs_dir, tables, criterion)
        else:
            fig, output = draw(args.runs_dir, tables)
        for path in save(fig, output, args.out_dir):
            print(f"wrote {path}")
        outputs.append(output)
    print(f"\nFont: {plt.rcParams['font.serif'][0]}")
    for output in outputs:
        print(f"\n{output.name}:")
        print("\n".join(output.lines) if output.lines else "  no group estimates")


if __name__ == "__main__":
    main()

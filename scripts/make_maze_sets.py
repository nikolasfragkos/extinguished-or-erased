"""Generate the fixed maze sets of docs/design.md, "Maze sets", into data/mazes/.

Each set is drawn from its own seed, saved with the seed, the generator version and a
SHA-256 of its layouts, then validated; finally no layout may appear in two sets. A
summary per set gives the count, mean d, mean shortest path to E, mean detour and the
rejection rate. Existing files are kept unless --force is given.

Usage:
    .venv/bin/python scripts/make_maze_sets.py
"""

import argparse
import os
from pathlib import Path

os.environ["SDL_VIDEODRIVER"] = "dummy"

import numpy as np

from relapse.layouts import (
    MAZE_SETS,
    GeneratedSet,
    check_disjoint,
    generate_set,
    layout_stats,
    validate_set,
    write_set,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = REPO_ROOT / "data" / "mazes"
SUMMARY_COLUMNS = (
    "set",
    "count",
    "mean d",
    "mean path to E",
    "mean detour",
    "rejected",
)


def summary_row(generated: GeneratedSet) -> tuple[str, ...]:
    """One summary line; d and detour are blank for the exit-only set."""
    stats = [layout_stats(layout) for layout in generated.layouts]

    def mean(key: str) -> str:
        values = [s[key] for s in stats if key in s]
        return f"{np.mean(values):.2f}" if values else "-"

    return (
        generated.spec.name,
        str(len(generated.layouts)),
        mean("d"),
        mean("path_to_exit"),
        mean("detour"),
        f"{generated.rejection_rate:.1%}",
    )


def format_table(rows: list[tuple[str, ...]]) -> str:
    """Left-align the set names and right-align the numbers."""
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    lines = []
    for row in rows:
        name, *numbers = row
        cells = [name.ljust(widths[0])]
        cells += [cell.rjust(w) for cell, w in zip(numbers, widths[1:], strict=True)]
        lines.append("  ".join(cells))
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--force", action="store_true", help="overwrite existing maze-set files"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Generate, save and validate every set, then check that they are disjoint."""
    args = parse_args(argv)
    paths = [args.out_dir / f"{spec.name}.json" for spec in MAZE_SETS]
    existing = [str(path) for path in paths if path.exists()]
    if existing and not args.force:
        raise SystemExit(f"Refusing to overwrite {existing}; pass --force to replace")

    rows = [SUMMARY_COLUMNS]
    for spec, path in zip(MAZE_SETS, paths, strict=True):
        generated = generate_set(spec)
        write_set(path, generated)
        validate_set(path)
        rows.append(summary_row(generated))
        print(f"Wrote and validated {path}", flush=True)
    check_disjoint(paths)
    print("No layout appears in two sets\n")
    print(format_table(rows))


if __name__ == "__main__":
    main()

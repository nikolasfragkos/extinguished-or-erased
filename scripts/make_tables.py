"""Write the paper's three tables, each as a LaTeX tabular and a CSV.

confirmatory: P1, P2, P3a and P3b with scripts/analyse.py's own tests.
network_layer: the 512-unit layer's probes and X response, copied from what
scripts/mechanism.py report wrote to runs/analysis/mechanism/.
per_seed: every seed's values behind the tests, as net counts (X-first minus N-first)
of the 300 probe episodes, and the X-naive agent's T in steps.

Only existing outputs are read, and no new kind of estimate is computed. The CSVs keep
full precision; the .tex files hold a bare tabular, without packages or caption. An
excluded or missing value is empty in the CSV and -- in the .tex file.

Usage:
    python scripts/make_tables.py [--runs-dir DIR] [--out-dir DIR]
"""

import argparse
import csv
import sys
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True  # write nothing outside --out-dir
sys.path.insert(0, str(Path(__file__).resolve().parent))

import analyse as an

from relapse.env import colour_assignment

OUT_DIR = an.RUNS_DIR / "tables"
MECHANISM = "mechanism"  # folder under runs/analysis/ of the network analyses
LAYER = "fc512"
ACQUIRED_STAGE = "acquired"
STAGES = {
    "init": "Untrained",
    ACQUIRED_STAGE: "Acquired",
    "removal_no_removal": "No removal",
    "removal_abrupt": "Abrupt",
    "removal_dra": "DRA",
    "removal_gradual": "Gradual",
    "removal_reverse": "Reverse",
    "removal_abrupt_b": "Abrupt in B",
}
TRANSFER_GROUP = "abrupt_b"  # removed in floor B, so its row 0 is the transfer there
TEST_LABELS = {  # short, so that the table fits one column
    "P1": "P1: abrupt, AAB",
    "P2": "P2: DRA resurgence",
    "P3a": "P3a: abrupt $-$ gradual",
    "P3b": "P3b: reverse $-$ gradual",
}
MISSING = "--"


@dataclass(frozen=True)
class Table:
    """One table: its CSV rows, and the column layout, header and body of its tabular."""

    name: str
    rows: list[dict[str, Any]]
    layout: str
    header: list[str]
    body: list[list[str]]

    def tex(self) -> str:
        lines = [f"\\begin{{tabular}}{{{self.layout}}}", "\\hline", *self.header, "\\hline"]
        lines += [" & ".join(cells) + " \\\\" for cells in self.body]
        return "\n".join([*lines, "\\hline", "\\end{tabular}"]) + "\n"


# Cells


def number(value: float, decimals: int = 0, signed: bool = False) -> str:
    """A number in LaTeX, in math mode if it has a sign; a rounded zero has none."""
    text = f"{value:{'+' if signed else ''}.{decimals}f}"
    if float(text) == 0:
        text = text.lstrip("+-")
    return f"${text}$" if text[0] in "+-" else text


def interval_cell(estimate: dict[str, float], decimals: int) -> str:
    """mean [low, high]"""
    mean, low, high = (number(estimate[k], decimals) for k in ("mean", "ci_low", "ci_high"))
    return f"{mean} [{low}, {high}]"


def optional(value: int | None, signed: bool = False) -> str:
    return MISSING if value is None else number(value, signed=signed)


# The tables


def confirmatory(result: an.Analysis) -> Table:
    """The four tests; the mean is a count of 300 unless P3 fell back to savings."""
    rows, body = [], []
    for t in result.tests:
        mean = sum(t.values) / len(t.values) if t.values else None
        if mean is not None and t.measure.startswith(("AAB", "resurgence")):
            mean_of_300 = float(mean * an.PROBE_EPISODES)
        else:
            mean_of_300 = None
        above = sum(v > 0 for v in t.values)
        supported = "yes" if t.supported else "no"
        rows.append(
            {
                "test": t.name,
                "measure": t.measure,
                "n": len(t.values),
                "mean_of_300": "" if mean_of_300 is None else mean_of_300,
                "seeds_above_0": above,
                "p": float(t.p),
                "p_exact": str(t.p),
                "holm_p": float(t.holm_p),
                "holm_p_exact": str(t.holm_p),
                "supported": supported,
            }
        )
        body.append(
            [
                TEST_LABELS[t.name],
                MISSING if mean_of_300 is None else number(mean_of_300, 1, signed=True),
                str(above),
                number(t.p, 3),
                number(t.holm_p, 3),
                supported,
            ]
        )
    header = [
        " & Mean & Seeds & & & \\\\",
        "Test & of 300 & above 0 & $p$ & Holm $p$ & Supported \\\\",
    ]
    return Table("confirmatory", rows, "lrcccc", header, body)


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        sys.exit(f"{path} is missing; run scripts/mechanism.py report first")
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def network_layer(runs_dir: Path) -> Table:
    """The 512-unit layer's estimates, as the mechanism report wrote them."""
    folder = Path(runs_dir) / "analysis" / MECHANISM

    def read(name: str, prefix: str = "", **match: str) -> dict[str, dict[str, float]]:
        """{stage: mean, ci_low, ci_high} of the rows that match."""
        path = folder / f"{name}.csv"
        found = {
            row["stage"]: {k: float(row[prefix + k]) for k in ("mean", "ci_low", "ci_high")}
            for row in read_rows(path)
            if all(row[key] == value for key, value in match.items())
        }
        lacking = [s for s in STAGES if s not in found]
        if name == "x_response":  # the acquired cosine is 1 by definition, so not listed
            lacking = [s for s in lacking if s != ACQUIRED_STAGE]
        if lacking:
            sys.exit(f"{path} has no {match} rows for {', '.join(lacking)}")
        return found

    measures = {  # estimates by stage, and the decimals shown
        "x_probe_acc": (read("probes_summary", "acc_", layer=LAYER, probe="x_presence"), 3),
        "n_probe_acc": (read("probes_summary", "acc_", layer=LAYER, probe="n_presence"), 3),
        "x_minus_n": (read("x_minus_n", "acc_", layer=LAYER), 3),
        "cosine": (read("x_response", measure="cosine_with_acquired"), 2),
        "context_acc": (read("probes_summary", "acc_", layer=LAYER, probe="context"), 3),
    }
    rows, body = [], []
    for stage, name in STAGES.items():
        row: dict[str, Any] = {"stage": stage, "name": name}
        cells = [name]
        for measure, (estimates, decimals) in measures.items():
            if measure == "cosine" and stage == ACQUIRED_STAGE:
                row |= {f"{measure}_mean": 1, f"{measure}_ci_low": "", f"{measure}_ci_high": ""}
                cells.append("1")
                continue
            row |= {f"{measure}_{key}": value for key, value in estimates[stage].items()}
            cells.append(interval_cell(estimates[stage], decimals))
        rows.append(row)
        body.append(cells)
    header = [
        " & X probe & N probe & & Cosine with & Context \\\\",
        "Model & accuracy & accuracy & X minus N & acquired X & accuracy \\\\",
    ]
    return Table("network_layer", rows, "lccccc", header, body)


def per_seed(result: an.Analysis, runs_dir: Path) -> Table:
    """One row per seed, with analyse.py's exclusions."""

    def of_300(score: Fraction) -> int:
        count = score * an.PROBE_EPISODES
        if count.denominator != 1:
            raise ValueError(f"{score} is not a count of {an.PROBE_EPISODES} episodes")
        return int(count)

    def row0_net(seed: int, group: str, phase: str) -> int | None:
        run = an.load_run(an.main_dir(runs_dir, seed, group, phase))
        return None if run is None else an.probe_from_counts(run.evals[0]).net

    def score(entry: dict[str, Any] | None, seed: int, arm: str) -> int | None:
        if entry is None or (seed, arm) in result.excluded:
            return None
        return of_300(entry["score"])

    floor = an.CONFIRMATORY_FLOOR
    rows, body = [], []
    for seed in result.valid_seeds:
        control = result.renewal.get((seed, an.CONTROL, floor))
        nets = {"transfer_b_net": row0_net(seed, TRANSFER_GROUP, "removal")}
        scores = {
            f"aab_{arm}": score(result.renewal.get((seed, arm, floor)), seed, arm)
            for arm in an.ARMS_IN_A
        }
        control_net = None if control is None else control["probe"].net
        arm = an.RESURGENCE_ARM
        resurgence = score(result.resurgence.get(seed), seed, arm)
        head_start = row0_net(seed, an.XNAIVE, "reacquisition")
        steps = result.reacquisition.get((seed, an.XNAIVE), {}).get("T")
        row = {
            "seed": seed,
            "x_colour": colour_assignment(seed)["X"],
            **nets,
            **scores,
            "no_removal_b_net": control_net,
            f"resurgence_{arm}": resurgence,
            "xnaive_head_start_net": head_start,
            "xnaive_T_steps": steps,
        }
        rows.append({key: "" if value is None else value for key, value in row.items()})
        body.append(
            [
                str(seed),
                row["x_colour"],
                optional(nets["transfer_b_net"]),
                *(optional(value, signed=True) for value in scores.values()),
                optional(control_net),
                optional(resurgence, signed=True),
                optional(head_start),
                MISSING if steps is None else f"{steps:,}",
            ]
        )
    header = [
        " & X & Transfer & \\multicolumn{4}{c}{AAB renewal score} & No removal & DRA "
        "& X-naive & X-naive \\\\",
        "\\cline{4-7}",
        "Seed & colour & to B & Abrupt & DRA & Gradual & Reverse & on B & resurgence "
        "& head start & $T$ (steps) \\\\",
    ]
    return Table("per_seed", rows, "clrrrrrrrrr", header, body)


def write_table(table: Table, out_dir: Path) -> list[Path]:
    tex, table_csv = (out_dir / f"{table.name}.{suffix}" for suffix in ("tex", "csv"))
    tex.write_text(table.tex())
    with table_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(table.rows[0]))
        writer.writeheader()
        writer.writerows(table.rows)
    return [tex, table_csv]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-dir", type=Path, default=an.RUNS_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args(argv)
    result = an.analyse(args.runs_dir)
    if not result.tests:
        sys.exit(f"Too few complete seeds in {args.runs_dir}: {len(result.complete_seeds)}")
    tables = [confirmatory(result), network_layer(args.runs_dir), per_seed(result, args.runs_dir)]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for table in tables:
        for path in write_table(table, args.out_dir):
            print(f"wrote {path}")


if __name__ == "__main__":
    main()

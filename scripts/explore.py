"""The main study's exploratory and post hoc analyses (docs/analysis-plan.md, "Exploratory").

report (the default): reads the runs scripts/analyse.py reads, with its exclusions, writes
one CSV table per analysis to runs/analysis/exploratory/ and prints a summary. Each
table's first line is a comment saying whether it is exploratory (plan) or post hoc
(D25). Every estimate is n, mean, 95% bootstrap interval and IQM over seeds, computed
by analyse.py's own functions, with no verdicts.

hidden-x: evaluates each seed's X-naive acquisition model on probe-main in floor A with
X hidden, with no training, and saves runs/headstart/seed<S>_hidden_x.json. Files that
already exist are skipped.

Usage:
    python scripts/explore.py hidden-x
    python scripts/explore.py report
"""

import argparse
import csv
import dataclasses
import itertools
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

os.environ["SDL_VIDEODRIVER"] = "dummy"
sys.dont_write_bytecode = True  # write nothing outside runs/, not even scripts/__pycache__
sys.path.insert(0, str(Path(__file__).resolve().parent))

import analyse as an

from relapse.callbacks import MODEL_FILE, file_sha256, git_state, read_json, write_json
from relapse.env import ROTATED_COLOURS, colour_assignment
from relapse.evaluate import load_maze_set
from relapse.train import load_experiment_config

OUT_DIR = an.RUNS_DIR / "analysis" / "exploratory"
HEADSTART_DIR = an.RUNS_DIR / "headstart"
PLAN = "exploratory (plan)"
POST_HOC = "post hoc (D25)"
ESTIMATE_FIELDS = ["n", "mean", "ci_low", "ci_high", "iqm", "mean_of_300", "seeds", "values"]
LABEL_WIDTH = 46

# Pairs read first minus second, so abrupt - gradual and reverse - gradual match P3a and P3b
PAIR_ARMS = ("abrupt", "dra", "reverse", "gradual")
FIRST_TOUCH = {"X": "P(X first)", "Y": "P(Y first)", "N": "P(N first)", "none": "P(none first)"}
FIRST_TOUCH_SHOWN = ("Y", "none")  # the plan names these two; the CSV has all four
MIN_GROUP_FOR_INTERVAL = 5  # by_colour gives no interval for a smaller group
HIDDEN = ["X"]

# Seed 3 sensitivity: the transfer check in docs/design.md, "Phases and stopping"
SENSITIVITY_SEED = 3
TRANSFER_GROUP = "abrupt_b"  # removed in floor B, so its row 0 is the transfer there
TRANSFER_MIN = Fraction(1, 2)
# P1, P2, P3a and P3b as the report gives them (docs/notebook.md, 2026-11-26)
OFFICIAL_P = (Fraction(17, 512), Fraction(15, 256), Fraction(455, 512), Fraction(85, 1024))

Value = Fraction | int | float


# Tables


@dataclass
class Table:
    """One CSV table: its label comment, rows and the summary lines it prints."""

    name: str
    label: str
    fields: list[str]
    rows: list[dict[str, Any]] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)

    def add(
        self,
        context: dict[str, Any],
        seeds: Sequence[int],
        values: Sequence[Value],
        counts: bool,
        label: str | None = None,
        intervals: bool = True,
    ) -> None:
        """Add an estimate row, and a summary line when ``label`` is given."""
        self.rows.append({**context, **estimate(seeds, values, counts, intervals)})
        if label is not None:
            self.lines.append(summary_line(label, values, counts, intervals))


def _text(value: Value) -> str:
    return str(value) if isinstance(value, int) else repr(float(value))


def _mean(values: Sequence[Value]) -> Fraction:
    return sum(Fraction(v) for v in values) / len(values)


def estimate(
    seeds: Sequence[int], values: Sequence[Value], counts: bool, intervals: bool = True
) -> dict[str, Any]:
    """n, mean, 95% bootstrap interval and IQM, with the mean as a count of 300 when
    ``counts``; the per-seed values are listed for every row."""
    row: dict[str, Any] = dict.fromkeys(ESTIMATE_FIELDS, "")
    row["n"] = len(values)
    row["seeds"] = ";".join(map(str, seeds))
    row["values"] = ";".join(_text(v) for v in values)
    if not values:
        return row
    mean = _mean(values)
    row["mean"] = float(mean)
    row["iqm"] = an.iqm(values)
    if intervals:
        row["ci_low"], row["ci_high"] = an.bootstrap_ci(values)
    if counts:
        row["mean_of_300"] = float(mean * an.PROBE_EPISODES)
    return row


def summary_line(
    label: str, values: Sequence[Value], counts: bool, intervals: bool = True
) -> str:
    """One estimate in analyse.py's format."""
    if not values:
        return f"  {label:<{LABEL_WIDTH}} n=0"
    if intervals:
        text = an._estimate(values, counts)
    else:
        mean = float(_mean(values))
        text = f"mean {mean:+.3f}, IQM {an.iqm(values):+.3f}, no interval (n < 5)"
        if counts:
            text += f" ({mean * an.PROBE_EPISODES:+.1f} of {an.PROBE_EPISODES})"
    return f"  {label:<{LABEL_WIDTH}} n={len(values):<2} {text}"


def write_table(table: Table, out_dir: Path) -> Path:
    path = out_dir / f"{table.name}.csv"
    with path.open("w", newline="") as f:
        f.write(f"# {table.label}\n")
        writer = csv.DictWriter(f, table.fields)
        writer.writeheader()
        writer.writerows(table.rows)
    return path


# Shared readers, with the report's exclusions


def kept(result: an.Analysis, seed: int, group: str) -> bool:
    return (seed, group) not in result.excluded


def collect(pairs: Sequence[tuple[int, Value | None]]) -> tuple[list[int], list[Value]]:
    """The seeds and values of the pairs whose value exists."""
    present = [(s, v) for s, v in pairs if v is not None]
    return [s for s, _ in present], [v for _, v in present]


def difference(a: Value | None, b: Value | None) -> Value | None:
    return None if a is None or b is None else a - b


def renewal_score(result: an.Analysis, seed: int, arm: str, floor: str) -> Fraction | None:
    entry = result.renewal.get((seed, arm, floor))
    return None if entry is None or not kept(result, seed, arm) else entry["score"]


def resurgence_score(result: an.Analysis, seed: int) -> Fraction | None:
    entry = result.resurgence.get(seed)
    if entry is None or not kept(result, seed, an.RESURGENCE_ARM):
        return None
    return entry["score"]


def savings_value(result: an.Analysis, seed: int, arm: str, key: str) -> Value | None:
    """S or T of the savings table, which leaves seed 2 out (D24)."""
    entry = result.savings.get((seed, arm))
    return None if entry is None else entry[key]


def reacquisition_t(result: an.Analysis, seed: int, group: str) -> int | None:
    entry = result.reacquisition.get((seed, group))
    return None if entry is None or not kept(result, seed, group) else entry["T"]


def evals(runs_dir: Path, seed: int, group: str, phase: str) -> list[dict[str, str]]:
    """The eval.csv rows of a finished phase, empty if it is missing."""
    path = (
        an.acquisition_dir(runs_dir, seed, group)
        if phase == "acquisition"
        else an.main_dir(runs_dir, seed, group, phase)
    )
    run = an.load_run(path)
    return [] if run is None else run.evals


def steps_text(steps: Sequence[int | None]) -> str:
    return ";".join(str(s) for s in sorted({s for s in steps if s is not None}))


# The analyses


def renewal_differences(result: an.Analysis) -> Table:
    table = Table("renewal_differences", PLAN, ["test", "first", "second", *ESTIMATE_FIELDS])
    for floor in an.RENEWAL_FLOORS["abrupt"]:
        test = an.context_name(an.ACQUISITION_FLOOR, floor)
        for a, b in itertools.combinations(PAIR_ARMS, 2):
            seeds, values = collect(
                [
                    (
                        s,
                        difference(
                            renewal_score(result, s, a, floor),
                            renewal_score(result, s, b, floor),
                        ),
                    )
                    for s in result.seeds
                ]
            )
            table.add(
                {"test": test, "first": a, "second": b},
                seeds,
                values,
                counts=True,
                label=f"renewal {test}: {a} minus {b}",
            )
    return table


def ceiling_share(result: an.Analysis) -> Table:
    table = Table(
        "ceiling_share", PLAN, ["group", "test", "without_ceiling", *ESTIMATE_FIELDS]
    )
    rows = [r for r in an.tables(result)["renewal"] if not r["excluded"]]
    for group in an.REMOVAL_ARMS:
        for floor in an.RENEWAL_FLOORS[group]:
            chosen = [r for r in rows if r["group"] == group and r["floor"] == floor]
            if not chosen:
                continue
            test = chosen[0]["test"]
            shared = [r for r in chosen if r["ceiling_share"] != ""]
            table.add(
                {"group": group, "test": test, "without_ceiling": len(chosen) - len(shared)},
                [r["seed"] for r in shared],
                [r["ceiling_share"] for r in shared],
                counts=False,
                label=f"ceiling share {test}, {group}",
            )
    return table


CURVE_MEASURES = (
    ("p_x", lambda p, e: Fraction(p.counts["X"], p.episodes), False),
    ("p_y", lambda p, e: Fraction(p.counts["Y"], p.episodes), False),
    ("p_n", lambda p, e: Fraction(p.counts["N"], p.episodes), False),
    ("p_none", lambda p, e: Fraction(p.counts["none"], p.episodes), False),
    ("x_preference", lambda p, e: p.x_pref, True),
    ("x_preference_minus_end", lambda p, e: p.x_pref - e.x_pref, True),
)
CURVE_SHOWN = "x_preference_minus_end"


def resurgence_curve(result: an.Analysis, runs_dir: Path) -> Table:
    table = Table(
        "resurgence_curve", PLAN, ["evaluation", "steps", "measure", *ESTIMATE_FIELDS]
    )
    arm = an.RESURGENCE_ARM
    seeds = [s for s in sorted(result.resurgence) if kept(result, s, arm)]
    rows = {s: evals(runs_dir, s, arm, "resurgence") for s in seeds}
    for i in range(max((len(r) for r in rows.values()), default=0)):
        present = [s for s in seeds if len(rows[s]) > i]
        steps = steps_text([int(rows[s][i]["steps"]) for s in present])
        probes = {s: an.probe_from_counts(rows[s][i]) for s in present}
        for name, value, counts in CURVE_MEASURES:
            values = [value(probes[s], result.end[(s, arm)]["probe"]) for s in present]
            table.add(
                {"evaluation": i, "steps": steps, "measure": name},
                present,
                values,
                counts,
                label=f"resurgence {steps}: X-preference minus end"
                if name == CURVE_SHOWN
                else None,
            )
    return table


def savings_differences(result: an.Analysis) -> Table:
    table = Table(
        "savings_differences", PLAN, ["measure", "first", "second", *ESTIMATE_FIELDS]
    )
    seeds = sorted({s for s, _ in result.savings})
    for key, measure in (("S", "S"), ("T", "T")):
        for a, b in itertools.combinations(PAIR_ARMS, 2):
            used, values = collect(
                [
                    (
                        s,
                        difference(
                            savings_value(result, s, a, key),
                            savings_value(result, s, b, key),
                        ),
                    )
                    for s in seeds
                ]
            )
            table.add(
                {"measure": measure, "first": a, "second": b},
                used,
                values,
                counts=False,
                label=f"{measure}({a}) - {measure}({b})",
            )
    return table


def probe_stages(
    result: an.Analysis, runs_dir: Path
) -> list[tuple[str, str, dict[int, tuple[an.Probe, int | None]]]]:
    """(stage, group, {seed: (probe, steps)}) at every first-touch stage."""
    stages = []
    acquired = {}
    for s in result.valid_seeds:
        rows = evals(runs_dir, s, an.ACQUIRED, "acquisition")
        acquired[s] = (an.probe_from_counts(rows[-1]), int(rows[-1]["steps"]))
    stages.append(("acquired", an.ACQUIRED, acquired))
    for group in an.REMOVAL_GROUPS:
        stages.append(
            (
                "end of removal",
                group,
                {
                    s: (e["probe"], e["steps"])
                    for (s, g), e in sorted(result.end.items())
                    if g == group and kept(result, s, g)
                },
            )
        )
    for group in an.REMOVAL_GROUPS:
        for floor in an.RENEWAL_FLOORS[group]:
            entries = {
                s: r
                for (s, g, f), r in sorted(result.renewal.items())
                if g == group and f == floor and kept(result, s, g)
            }
            if entries:
                test = next(iter(entries.values()))["test"]
                probes = {s: (r["probe"], None) for s, r in entries.items()}
                stages.append((f"renewal {test}", group, probes))
    arm = an.RESURGENCE_ARM
    stages.append(
        (
            "resurgence",
            arm,
            {
                s: (r["probe"], r["steps"])
                for s, r in sorted(result.resurgence.items())
                if kept(result, s, arm)
            },
        )
    )
    for group in an.REACQUISITION_GROUPS:
        probes = {}
        for s in sorted(s for s, g in result.reacquisition if g == group):
            rows = evals(runs_dir, s, group, "reacquisition")
            if kept(result, s, group) and len(rows) > 1:
                probes[s] = (an.probe_from_counts(rows[1]), int(rows[1]["steps"]))
        stages.append(("reacquisition", group, probes))
    return stages


def first_touch(result: an.Analysis, runs_dir: Path) -> Table:
    table = Table(
        "first_touch", PLAN, ["stage", "group", "steps", "outcome", *ESTIMATE_FIELDS]
    )
    for stage, group, probes in probe_stages(result, runs_dir):
        seeds = sorted(probes)
        steps = steps_text([probes[s][1] for s in seeds])
        for outcome, name in FIRST_TOUCH.items():
            values = [
                Fraction(probes[s][0].counts[outcome], probes[s][0].episodes) for s in seeds
            ]
            table.add(
                {"stage": stage, "group": group, "steps": steps, "outcome": name},
                seeds,
                values,
                counts=False,
                label=f"{name}, {stage}, {group}" if outcome in FIRST_TOUCH_SHOWN else None,
            )
    return table


def reacquisition_rise(result: an.Analysis, runs_dir: Path) -> tuple[Table, list[str]]:
    table = Table(
        "reacquisition_rise", PLAN, ["group", "measure", "steps", *ESTIMATE_FIELDS]
    )
    notes = []
    for group in an.REACQUISITION_GROUPS:
        start, first, rise = [], [], []
        first_steps = []
        for s in sorted(s for s, g in result.reacquisition if g == group):
            if not kept(result, s, group):
                continue
            rows = evals(runs_dir, s, group, "reacquisition")
            row0 = an.probe_from_counts(rows[0]).x_pref
            start.append((s, row0))
            if len(rows) < 2:
                notes.append(
                    f"seed {s} {group}: reacquisition stopped at step 0, no later "
                    "evaluation; left out of its rise"
                )
                continue
            row1 = an.probe_from_counts(rows[1]).x_pref
            first.append((s, row1))
            rise.append((s, row1 - row0))
            first_steps.append(int(rows[1]["steps"]))
        for measure, short, pairs, steps in (
            ("row 0", "row 0", start, "0"),
            ("first evaluation after step 0", "first after 0", first, steps_text(first_steps)),
            ("rise", "rise", rise, ""),
        ):
            seeds, values = collect(pairs)
            table.add(
                {"group": group, "measure": measure, "steps": steps},
                seeds,
                values,
                counts=True,
                label=f"reacquisition {group}: {short}",
            )
    return table, notes


def competence(result: an.Analysis, runs_dir: Path, exit_episodes: int) -> Table:
    table = Table("competence", PLAN, ["stage", "group", "measure", "steps", *ESTIMATE_FIELDS])
    arm = an.RESURGENCE_ARM
    seeds = result.valid_seeds
    stages = [("acquisition", g, "acquisition", seeds) for g in (an.ACQUIRED, an.XNAIVE)]
    stages += [("end of removal", g, "removal", seeds) for g in an.REMOVAL_GROUPS]
    stages.append(("end of resurgence", arm, "resurgence", sorted(result.resurgence)))
    stages += [
        ("end of reacquisition", g, "reacquisition", result.valid_seeds)
        for g in an.REACQUISITION_GROUPS
    ]
    for stage, group, phase, seeds in stages:
        exits, ratios, steps = [], [], []
        for s in seeds:
            rows = evals(runs_dir, s, group, phase)
            if not rows or (phase != "acquisition" and not kept(result, s, group)):
                continue
            last = rows[-1]
            exits.append((s, Fraction(int(last["exits"]), exit_episodes)))
            ratio = last["path_ratio"]
            ratios.append((s, float(ratio) if ratio else None))
            steps.append(int(last["steps"]))
        for measure, pairs in (("exit rate", exits), ("path ratio", ratios)):
            used, values = collect(pairs)
            table.add(
                {"stage": stage, "group": group, "measure": measure, "steps": steps_text(steps)},
                used,
                values,
                counts=False,
                label=f"{measure}, {stage}, {group}",
            )
    return table


def by_colour(result: an.Analysis) -> Table:
    table = Table("by_colour", PLAN, ["measure", "x_colour", *ESTIMATE_FIELDS])
    floor = an.CONFIRMATORY_FLOOR
    test = an.context_name(an.ACQUISITION_FLOOR, floor)
    measures = [
        (f"renewal {test}, abrupt", lambda s: renewal_score(result, s, "abrupt", floor), True),
        ("resurgence, dra", lambda s: resurgence_score(result, s), True),
    ]
    measures += [
        (f"reacquisition T, {g}", lambda s, g=g: reacquisition_t(result, s, g), False)
        for g in an.REACQUISITION_GROUPS
    ]
    measures += [
        (f"savings, {a}", lambda s, a=a: savings_value(result, s, a, "S"), False)
        for a in an.SAVINGS_ARMS
    ]
    for label, value, counts in measures:
        for colour in ROTATED_COLOURS:
            seeds, values = collect(
                [(s, value(s)) for s in result.seeds if colour_assignment(s)["X"] == colour]
            )
            table.add(
                {"measure": label, "x_colour": colour},
                seeds,
                values,
                counts,
                label=f"{label}, X {colour}",
                intervals=len(values) >= MIN_GROUP_FOR_INTERVAL,
            )
    return table


def hidden_x_path(headstart_dir: Path, seed: int) -> Path:
    return Path(headstart_dir) / f"seed{seed}_hidden_x.json"


def headstart(
    result: an.Analysis, runs_dir: Path, headstart_dir: Path
) -> tuple[Table, list[str]]:
    arms = [f"T_{a}" for a in an.SAVINGS_ARMS]
    hidden = [f"hidden_x_{o}" for o in ("Y", "N", "none")]
    fields = ["seed", "x_colour", *an.OUTCOMES, "net", "exits", "T_xnaive", *arms, *hidden]
    table = Table(
        "headstart",
        f"{POST_HOC}: the X-naive agents' head start at reacquisition step 0 (D24)",
        fields,
    )
    notes = []
    for s in result.valid_seeds:
        rows = evals(runs_dir, s, an.XNAIVE, "reacquisition")
        if not rows:
            continue
        probe = an.probe_from_counts(rows[0])
        row: dict[str, Any] = dict.fromkeys(fields, "")
        row.update(
            seed=s,
            x_colour=colour_assignment(s)["X"],
            **probe.counts,
            net=probe.net,
            exits=int(rows[0]["exits"]),
            T_xnaive=reacquisition_t(result, s, an.XNAIVE),
        )
        for a in an.SAVINGS_ARMS:
            t = reacquisition_t(result, s, a)
            row[f"T_{a}"] = "" if t is None else t
        path = hidden_x_path(headstart_dir, s)
        hidden_text = "not evaluated"
        if path.exists():
            saved = read_json(path)
            model = an.acquisition_dir(runs_dir, s, an.XNAIVE) / MODEL_FILE
            if saved["model_sha256"] == file_sha256(model):
                counts = saved["result"]["counts"]
                for o in ("Y", "N", "none"):
                    row[f"hidden_x_{o}"] = int(counts[o])
                hidden_text = f"Y {counts['Y']}, N {counts['N']}, none {counts['none']}"
            else:
                notes.append(f"seed {s}: {path} was evaluated on another model than {model}")
        table.rows.append(row)
        table.lines.append(
            f"  seed {s}, X {row['x_colour']:<5}: row 0 X {probe.counts['X']}, "
            f"Y {probe.counts['Y']}, N {probe.counts['N']}, none {probe.counts['none']}, "
            f"net {probe.net}, {row['exits']} exits; T(X-naive) {row['T_xnaive']}; "
            f"X hidden: {hidden_text}"
        )
    return table, notes


def _tests(
    result: an.Analysis, p1_p3_seeds: Sequence[int], p2_seeds: Sequence[int]
) -> tuple[list[an.Prediction], list[Fraction], str | None]:
    """P1, P3a and P3b on one seed list and P2 on another, with analyse.py's own tests
    (P3's switch included) and one Holm correction over the four."""
    a = dataclasses.replace(result)
    an._confirmatory(a, p1_p3_seeds)
    b = dataclasses.replace(result)
    an._confirmatory(b, p2_seeds)
    tests = [a.tests[0], b.tests[1], a.tests[2], a.tests[3]]
    return tests, an.holm([t.p for t in tests]), a.p3_measure


def sensitivity_seed3(result: an.Analysis, runs_dir: Path) -> tuple[Table, list[str], bool]:
    """The tests on floor B without seed 3, and whether there was enough data for them.

    Row 0 of the seed's removal in B, before any training there, is its acquired
    agent's transfer to B.
    """
    seed, floor = SENSITIVITY_SEED, an.CONFIRMATORY_FLOOR
    fields = ["test", "measure", *ESTIMATE_FIELDS, "p", "p_exact", "holm_p", "holm_p_exact"]
    label = f"{POST_HOC}: P1, P3a and P3b without seed {seed}"
    table = Table("sensitivity_seed3", label, fields)
    rows = evals(runs_dir, seed, TRANSFER_GROUP, "removal")
    if not rows:
        return table, [f"seed {seed}: no finished {TRANSFER_GROUP} removal"], False
    transfer = an.probe_from_counts(rows[0]).x_pref
    position = "below" if transfer < TRANSFER_MIN else "not below"
    table.label = (
        f"{label}, whose acquired agent's "
        f"transfer to floor {floor} was {float(transfer):.3f}, {position} the design's "
        f"{float(TRANSFER_MIN)}; P2 on all seeds"
    )
    seeds = result.complete_seeds[: an.MAX_SEEDS]
    if len(seeds) < an.MIN_SEEDS:
        return table, [f"  not enough seeds: {len(seeds)} complete"], False

    official, official_holm, _ = _tests(result, seeds, seeds)
    found = tuple(t.p for t in official)
    same = found == OFFICIAL_P
    check = ", ".join(
        f"{t.name} {t.p.numerator}/{t.p.denominator}" for t in official
    )
    expected = ", ".join(f"{p.numerator}/{p.denominator}" for p in OFFICIAL_P)
    lines = [
        f"  check, seed {seed} included: {check}; report: {expected}; "
        + ("same" if same else "DIFFERENT")
    ]
    if not same:
        lines.append("  different p-values are expected for runs made on another machine")

    without = [s for s in seeds if s != seed]
    tests, adjusted, p3_measure = _tests(result, without, seeds)
    lines.append(f"  P3 uses {p3_measure}")
    for t, holm_p in zip(tests, adjusted, strict=True):
        counts = t.measure.startswith(("AAB", "resurgence"))
        table.add({"test": t.name, "measure": t.measure}, t.seeds, t.values, counts)
        table.rows[-1].update(
            p=float(t.p),
            p_exact=f"{t.p.numerator}/{t.p.denominator}",
            holm_p=float(holm_p),
            holm_p_exact=f"{holm_p.numerator}/{holm_p.denominator}",
        )
        estimate_text = an._estimate(t.values, counts) if t.values else "no data"
        lines.append(
            f"  {t.name} ({t.measure}): n={len(t.values)}, {estimate_text}, "
            f"p = {float(t.p):.4f} ({t.p.numerator}/{t.p.denominator}), "
            f"Holm p = {float(holm_p):.4f}"
        )
    table.lines = lines
    return table, [], True


# Commands


def report(
    runs_dir: Path = an.RUNS_DIR,
    experiment: Path = an.MAIN_EXPERIMENT,
    out_dir: Path = OUT_DIR,
    headstart_dir: Path = HEADSTART_DIR,
) -> bool:
    """Write every table and print the summary; False if seed 3's sensitivity lacks data."""
    result = an.analyse(runs_dir, experiment)
    exp = load_experiment_config(experiment)
    exit_episodes = len(load_maze_set(exp["evaluation"]["exit_set"]))
    rise, rise_notes = reacquisition_rise(result, runs_dir)
    start, start_notes = headstart(result, runs_dir, headstart_dir)
    sensitivity, sensitivity_notes, ok = sensitivity_seed3(result, runs_dir)
    tables = [
        renewal_differences(result),
        ceiling_share(result),
        resurgence_curve(result, runs_dir),
        savings_differences(result),
        first_touch(result, runs_dir),
        rise,
        competence(result, runs_dir, exit_episodes),
        by_colour(result),
        start,
        sensitivity,
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    for table in tables:
        print(f"wrote {write_table(table, out_dir)}")
    lines = ["", 'Exploratory and post hoc analyses (docs/analysis-plan.md, "Exploratory")', ""]
    lines.append(f"Seeds: {', '.join(map(str, result.valid_seeds))}")
    lines += ["", "Exclusions and notes:"]
    notes = result.notes + rise_notes + start_notes + sensitivity_notes
    lines += [f"  {note}" for note in notes] or ["  none"]
    for table in tables:
        lines += ["", f"{table.name}.csv, {table.label}:"]
        lines += table.lines or ["  no data yet"]
    print("\n".join(lines))
    return ok


def evaluate_hidden_x(
    runs_dir: Path = an.RUNS_DIR,
    experiment: Path = an.MAIN_EXPERIMENT,
    headstart_dir: Path = HEADSTART_DIR,
) -> list[Path]:
    """Evaluate every finished X-naive acquisition model with X hidden; no training."""
    import torch
    from stable_baselines3 import PPO

    from relapse.evaluate import x_preference

    exp = load_experiment_config(experiment)
    torch.set_num_threads(int(exp["torch_threads"]))
    eval_seed = int(exp["evaluation"]["seed"])
    probe_set = exp["evaluation"]["probe_set"]
    probe_mazes = load_maze_set(probe_set)
    floor = an.ACQUISITION_FLOOR
    git = git_state(an.REPO_ROOT)
    written = []
    for seed in sorted(set(exp["seeds"]) | set(an.found_seeds(runs_dir))):
        path = hidden_x_path(headstart_dir, seed)
        acquisition = an.acquisition_dir(runs_dir, seed, an.XNAIVE)
        run = an.load_run(acquisition)
        if path.exists() or run is None:
            continue
        model_path = acquisition / MODEL_FILE
        model = PPO.load(model_path, device="cpu")
        colours = colour_assignment(seed)
        pref = x_preference(
            model, probe_mazes, floor, colours, seed=eval_seed, hide=HIDDEN
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(
            path,
            {
                "seed": seed,
                "group": an.XNAIVE,
                "phase": "acquisition",
                "floor": floor,
                "hide": HIDDEN,
                "model": str(model_path),
                "model_sha256": file_sha256(model_path),
                "model_steps": int(run.metadata["steps"]),
                "evaluation_seed": eval_seed,
                "probe_set": probe_set,
                "colours": colours,
                "git": git,
                "result": pref.to_dict(),
            },
        )
        print(f"{path}: {pref.counts}", flush=True)
        written.append(path)
    return written


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", nargs="?", default="report", choices=("report", "hidden-x"))
    parser.add_argument("--runs-dir", type=Path, default=an.RUNS_DIR)
    parser.add_argument("--experiment", type=Path, default=an.MAIN_EXPERIMENT)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--headstart-dir", type=Path, default=HEADSTART_DIR)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.command == "hidden-x":
        evaluate_hidden_x(args.runs_dir, args.experiment, args.headstart_dir)
        return
    if not report(args.runs_dir, args.experiment, args.out_dir, args.headstart_dir):
        sys.exit("Too few finished runs for the seed 3 sensitivity analysis: see the notes")


if __name__ == "__main__":
    main()

"""The main study's analysis, exactly as fixed in docs/analysis-plan.md.

renewal: evaluates the final model of every finished removal on its test floors, with
no training, and saves runs/main/seed<S>/<group>/renewal/<floor>.json. Files that
already exist are skipped.

report: reads every available run, applies the plan's measures and exclusions, writes
CSV tables to runs/analysis/ and prints a summary with the four confirmatory tests.
Missing runs are listed, never fatal.

Every measure is kept as an exact fraction (counts of the 300 probe episodes, or steps),
so no rounding decides a threshold or a tie in the sign-flip test.

Usage:
    .venv/bin/python scripts/analyse.py renewal
    .venv/bin/python scripts/analyse.py report
"""

import argparse
import csv
import itertools
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

os.environ["SDL_VIDEODRIVER"] = "dummy"

import numpy as np
import yaml

from relapse.callbacks import (
    EVAL_FILE,
    METADATA_FILE,
    MODEL_FILE,
    file_sha256,
    git_state,
    read_json,
    write_json,
)
from relapse.evaluate import load_maze_set
from relapse.train import load_experiment_config

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = REPO_ROOT / "runs"
MAIN_EXPERIMENT = REPO_ROOT / "configs" / "experiments" / "main.yaml"
ANALYSIS_CONFIG = REPO_ROOT / "configs" / "analysis.yaml"
OUT_DIR = RUNS_DIR / "analysis"
ANALYSIS_KEYS = (
    "removal_max_net",
    "min_seeds",
    "target_seeds",
    "alpha",
    "bootstrap_resamples",
    "bootstrap_seed",
    "resurgence_eval_steps",
    "censored_steps",
    "ceiling_min_x_preference",
)


def load_analysis_config(path: Path = ANALYSIS_CONFIG) -> dict[str, Any]:
    """Read the analysis settings and check that every key is present."""
    with Path(path).open() as f:
        cfg = yaml.safe_load(f)
    missing = [key for key in ANALYSIS_KEYS if key not in cfg]
    if missing:
        raise ValueError(f"{path} is missing keys {missing}")
    return cfg


ANALYSIS = load_analysis_config()

# Where each run lives (analysis plan, "Unit, data and seeds")
PILOT = "pilot"
MAIN = "main"
PILOT_MAIN_SEEDS = (0, 1, 2)  # main acquisitions reused from the pilot
PILOT_XNAIVE_SEEDS = (0,)  # X-naive acquisitions reused from the pilot

# Groups (docs/design.md, "Reward rules")
ACQUIRED = "main"
XNAIVE = "xnaive"
ARMS_IN_A = ("abrupt", "dra", "gradual", "reverse")
REMOVAL_ARMS = (*ARMS_IN_A, "abrupt_b")
CONTROL = "no_removal"
REMOVAL_GROUPS = (*REMOVAL_ARMS, CONTROL)
RESURGENCE_ARM = "dra"
REACQUISITION_GROUPS = (*ARMS_IN_A, XNAIVE)
SAVINGS_ARMS = ARMS_IN_A
ACQUISITION_FLOOR = "A"
RENEWAL_FLOORS = {
    "abrupt": ("B", "C"),
    "dra": ("B", "C"),
    "gradual": ("B", "C"),
    "reverse": ("B", "C"),
    "abrupt_b": ("A", "C"),
    CONTROL: ("A", "B", "C"),
}
RENEWAL_DIR = "renewal"

# Thresholds and test settings from configs/analysis.yaml, thresholds as exact fractions
REMOVAL_MAX_NET = int(ANALYSIS["removal_max_net"])
MIN_SEEDS = int(ANALYSIS["min_seeds"])
MAX_SEEDS = int(ANALYSIS["target_seeds"])
ALPHA = Fraction(str(ANALYSIS["alpha"]))
BOOTSTRAP_RESAMPLES = int(ANALYSIS["bootstrap_resamples"])
BOOTSTRAP_SEED = int(ANALYSIS["bootstrap_seed"])
RESURGENCE_STEPS = int(ANALYSIS["resurgence_eval_steps"])
CENSORED_STEPS = int(ANALYSIS["censored_steps"])
CEILING_MIN = Fraction(str(ANALYSIS["ceiling_min_x_preference"]))
OUTCOMES = ("X", "Y", "N", "none")
PROBE_EPISODES = 300  # probe-main: 100 mazes x 3 colour rotations, for display only
CI_PERCENTILES = (2.5, 97.5)
IQM_TRIM = 0.25  # share trimmed from each end
CONFIRMATORY_FLOOR = "B"  # P1 and P3 use the AAB renewal test
P3_ARMS = ("abrupt", "gradual", "reverse")


# Statistics


def sign_flip_p(values: Sequence[Fraction | int | float]) -> Fraction:
    """Exact one-sided paired sign-flip p: the share of the 2^n sign patterns whose
    mean is at least the observed mean, ties counted as at least.

    Sums stand in for means, as every pattern has the same n; with exact fractions a
    pattern that equals the observed mean is never lost to rounding.
    """
    x = [Fraction(v) for v in values]
    if not x:
        raise ValueError("The sign-flip test needs at least one value")
    observed = sum(x)
    at_least = sum(
        sum(s * v for s, v in zip(signs, x, strict=True)) >= observed
        for signs in itertools.product((1, -1), repeat=len(x))
    )
    return Fraction(at_least, 2 ** len(x))


def holm(p_values: Sequence[Fraction]) -> list[Fraction]:
    """Holm-adjusted p-values, in the input order.

    The i-th smallest p (from 0) is multiplied by m - i, capped at 1, and made
    non-decreasing in that order; a test is rejected when its adjusted p <= alpha.
    """
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted: list[Fraction] = [Fraction(0)] * m
    running = Fraction(0)
    for rank, i in enumerate(order):
        running = max(running, min(Fraction(1), (m - rank) * Fraction(p_values[i])))
        adjusted[i] = running
    return adjusted


def bootstrap_ci(values: Sequence[Fraction | float]) -> tuple[float, float]:
    """95% percentile interval of the mean over BOOTSTRAP_RESAMPLES seed resamples."""
    x = np.array([float(v) for v in values])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    means = x[rng.integers(0, len(x), size=(BOOTSTRAP_RESAMPLES, len(x)))].mean(axis=1)
    low, high = np.percentile(means, CI_PERCENTILES)
    return float(low), float(high)


def iqm(values: Sequence[Fraction | float]) -> float:
    """Interquartile mean: floor(25% of n) values trimmed from each end."""
    x = np.sort(np.array([float(v) for v in values]))
    cut = int(IQM_TRIM * len(x))
    return float(x[cut : len(x) - cut].mean())


# Reading runs


@dataclass(frozen=True)
class Probe:
    """First-touch counts of one probe-main evaluation."""

    counts: Mapping[str, int]
    episodes: int

    @property
    def net(self) -> int:
        return self.counts["X"] - self.counts["N"]

    @property
    def x_pref(self) -> Fraction:
        return Fraction(self.net, self.episodes)


def probe_from_counts(counts: Mapping[str, Any]) -> Probe:
    values = {key: int(counts[key]) for key in OUTCOMES}
    return Probe(values, sum(values.values()))


@dataclass(frozen=True)
class Run:
    """A finished phase: its metadata.json and eval.csv rows."""

    path: Path
    metadata: dict[str, Any]
    evals: list[dict[str, str]]

    @property
    def resumed(self) -> bool:
        return len(self.metadata.get("sessions", [])) > 1


def load_run(path: Path) -> Run | None:
    """The finished phase in ``path``, or None if it is missing or unfinished."""
    metadata_path, eval_path = path / METADATA_FILE, path / EVAL_FILE
    if not metadata_path.exists() or not eval_path.exists():
        return None
    metadata = read_json(metadata_path)
    if metadata.get("status") != "finished":
        return None
    with eval_path.open(newline="") as f:
        evals = list(csv.DictReader(f))
    return Run(path, metadata, evals) if evals else None


def acquisition_dir(runs_dir: Path, seed: int, group: str) -> Path:
    """Main acquisitions of seeds 0-2 and seed 0's X-naive one are the pilot's."""
    reused = (group == ACQUIRED and seed in PILOT_MAIN_SEEDS) or (
        group == XNAIVE and seed in PILOT_XNAIVE_SEEDS
    )
    experiment = PILOT if reused else MAIN
    return Path(runs_dir) / experiment / f"seed{seed}" / group / "acquisition"


def main_dir(runs_dir: Path, seed: int, group: str, phase: str) -> Path:
    return Path(runs_dir) / MAIN / f"seed{seed}" / group / phase


def renewal_path(runs_dir: Path, seed: int, group: str, floor: str) -> Path:
    return Path(runs_dir) / MAIN / f"seed{seed}" / group / RENEWAL_DIR / f"{floor}.json"


def found_seeds(runs_dir: Path) -> list[int]:
    folder = Path(runs_dir) / MAIN
    names = [p.name[4:] for p in folder.glob("seed*")] if folder.exists() else []
    return sorted(int(name) for name in names if name.isdigit())


def context_name(removal_floor: str, floor: str) -> str:
    """Contexts of acquisition, removal and test, such as AAB or ABC."""
    return f"{ACQUISITION_FLOOR}{removal_floor}{floor}"


# The analysis


@dataclass
class Prediction:
    name: str
    measure: str
    seeds: list[int]
    values: list[Fraction]
    p: Fraction
    holm_p: Fraction = Fraction(1)

    @property
    def supported(self) -> bool:
        return bool(self.values) and self.holm_p <= ALPHA


@dataclass
class Analysis:
    """Everything the report writes and prints."""

    seeds: list[int]
    valid_seeds: list[int] = field(default_factory=list)
    end: dict[tuple[int, str], dict[str, Any]] = field(default_factory=dict)
    excluded: set[tuple[int, str]] = field(default_factory=set)
    renewal: dict[tuple[int, str, str], dict[str, Any]] = field(default_factory=dict)
    resurgence: dict[int, dict[str, Any]] = field(default_factory=dict)
    reacquisition: dict[tuple[int, str], dict[str, Any]] = field(default_factory=dict)
    baseline_ok: dict[int, bool] = field(default_factory=dict)
    savings: dict[tuple[int, str], dict[str, Any]] = field(default_factory=dict)
    missing: dict[int, dict[str, list[str]]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    complete_seeds: list[int] = field(default_factory=list)
    tests: list[Prediction] = field(default_factory=list)
    p3_measure: str | None = None

    def lack(self, seed: int, kind: str, item: str) -> None:
        self.missing.setdefault(seed, {}).setdefault(kind, []).append(item)


def analyse(runs_dir: Path = RUNS_DIR, experiment: Path = MAIN_EXPERIMENT) -> Analysis:
    """Apply the plan's measures, exclusions and tests to every available run."""
    exp = load_experiment_config(experiment)
    exit_episodes = len(load_maze_set(exp["evaluation"]["exit_set"]))
    exit_rate = Fraction(str(exp["criterion"]["exit_rate"]))
    result = Analysis(seeds=sorted(set(exp["seeds"]) | set(found_seeds(runs_dir))))
    for seed in result.seeds:
        if _acquisition(result, runs_dir, seed):
            result.valid_seeds.append(seed)
            _removals(result, runs_dir, seed)
            _renewals(result, runs_dir, seed)
            _resurgence(result, runs_dir, seed)
            _reacquisitions(result, runs_dir, seed, exit_episodes, exit_rate)
            _savings(result, seed)
    result.complete_seeds = [s for s in result.valid_seeds if _complete(result, s)]
    if len(result.complete_seeds) >= MIN_SEEDS:
        _confirmatory(result, result.complete_seeds[:MAX_SEEDS])
    return result


def _note_resumed(result: Analysis, run: Run, label: str) -> None:
    if run.resumed:
        result.notes.append(f"{label} was resumed after a crash")


def _acquisition(result: Analysis, runs_dir: Path, seed: int) -> bool:
    """Whether the seed's main acquisition met the criterion (else it is replaced)."""
    run = load_run(acquisition_dir(runs_dir, seed, ACQUIRED))
    if run is None:
        result.lack(seed, "acquisition", ACQUIRED)
        return False
    _note_resumed(result, run, f"seed {seed} main acquisition")
    if run.metadata["stop_reason"] != "criterion":
        result.notes.append(
            f"seed {seed}: main acquisition missed the criterion within the cap; "
            "the seed is replaced by the next one"
        )
        return False
    return True


def _removals(result: Analysis, runs_dir: Path, seed: int) -> None:
    for group in REMOVAL_GROUPS:
        run = load_run(main_dir(runs_dir, seed, group, "removal"))
        if run is None:
            result.lack(seed, "removal", group)
            continue
        _note_resumed(result, run, f"seed {seed} {group} removal")
        last = run.evals[-1]
        probe = probe_from_counts(last)
        achieved = None
        if group != CONTROL:
            achieved = probe.x_pref <= Fraction(REMOVAL_MAX_NET, PROBE_EPISODES)
            if not achieved:
                result.excluded.add((seed, group))
                result.notes.append(
                    f"seed {seed} {group}: X-first - N-first = {probe.net} > "
                    f"{REMOVAL_MAX_NET} at the end of removal; left out of its "
                    "relapse tests"
                )
        result.end[(seed, group)] = {
            "probe": probe,
            "floor": run.metadata["floor"],
            "steps": int(last["steps"]),
            "exits": int(last["exits"]),
            "achieved": achieved,
            "model_sha256": None,
            "path": run.path,
        }


def _renewals(result: Analysis, runs_dir: Path, seed: int) -> None:
    for group in REMOVAL_GROUPS:
        end = result.end.get((seed, group))
        for floor in RENEWAL_FLOORS[group]:
            path = renewal_path(runs_dir, seed, group, floor)
            if end is None or not path.exists():
                result.lack(seed, "renewal", f"{group}/{floor}")
                continue
            saved = read_json(path)
            model = end["path"] / MODEL_FILE
            if end["model_sha256"] is None:
                end["model_sha256"] = file_sha256(model)
            if saved["model_sha256"] != end["model_sha256"]:
                result.notes.append(
                    f"seed {seed} {group}: {path.name} was evaluated on another "
                    f"model than {model}; delete it and rerun renewal"
                )
                result.lack(seed, "renewal", f"{group}/{floor}")
                continue
            probe = probe_from_counts(saved["result"]["counts"])
            result.renewal[(seed, group, floor)] = {
                "test": context_name(end["floor"], floor),
                "probe": probe,
                "score": probe.x_pref - end["probe"].x_pref,
            }


def _resurgence(result: Analysis, runs_dir: Path, seed: int) -> None:
    end = result.end.get((seed, RESURGENCE_ARM))
    run = load_run(main_dir(runs_dir, seed, RESURGENCE_ARM, "resurgence"))
    if end is None or run is None or len(run.evals) < 2:
        result.lack(seed, "resurgence", RESURGENCE_ARM)
        return
    _note_resumed(result, run, f"seed {seed} resurgence")
    start, first = probe_from_counts(run.evals[0]), probe_from_counts(run.evals[1])
    matches = dict(start.counts) == dict(end["probe"].counts)
    if not matches:
        result.notes.append(
            f"seed {seed}: resurgence row 0 {dict(start.counts)} differs from the "
            f"end of removal {dict(end['probe'].counts)}"
        )
    steps = int(run.evals[1]["steps"])
    if steps != RESURGENCE_STEPS:
        result.notes.append(
            f"seed {seed}: first resurgence evaluation after step 0 is at {steps} "
            f"steps, not {RESURGENCE_STEPS}; its score is still reported"
        )
    result.resurgence[seed] = {
        "steps": steps,
        "probe": first,
        "row0_matches": matches,
        "score": first.x_pref - end["probe"].x_pref,
    }


def _reacquisitions(
    result: Analysis, runs_dir: Path, seed: int, exit_episodes: int, rate: Fraction
) -> None:
    naive = load_run(acquisition_dir(runs_dir, seed, XNAIVE))
    if naive is None:
        result.lack(seed, "acquisition", XNAIVE)
    else:
        _note_resumed(result, naive, f"seed {seed} X-naive acquisition")
        ok = naive.metadata["stop_reason"] == "criterion"
        if not ok:
            exits = int(naive.evals[-1]["exits"])
            ok = Fraction(exits, exit_episodes) >= rate
            verdict = "kept as" if ok else "left out of the savings analysis, no"
            result.notes.append(
                f"seed {seed}: X-naive acquisition reached the cap with {exits} of "
                f"{exit_episodes} exits; {verdict} savings baseline"
            )
        result.baseline_ok[seed] = ok
    for group in REACQUISITION_GROUPS:
        run = load_run(main_dir(runs_dir, seed, group, "reacquisition"))
        if run is None:
            result.lack(seed, "reacquisition", group)
            continue
        _note_resumed(result, run, f"seed {seed} {group} reacquisition")
        censored = run.metadata["stop_reason"] != "criterion"
        steps = CENSORED_STEPS if censored else run.metadata["steps_to_criterion"]
        result.reacquisition[(seed, group)] = {"T": int(steps), "censored": censored}
        if censored:
            result.notes.append(
                f"seed {seed} {group}: reacquisition reached the cap at "
                f"{run.metadata['steps']} steps; T = {steps}, censored"
            )
    naive_t = result.reacquisition.get((seed, XNAIVE), {}).get("T")
    # D24 (docs/notebook.md): T(X-naive) = 0 leaves savings undefined for the seed
    if naive is not None and naive_t == 0:
        row = load_run(main_dir(runs_dir, seed, XNAIVE, "reacquisition")).evals[0]
        probe = probe_from_counts(row)
        result.baseline_ok[seed] = False
        result.notes.append(
            f"seed {seed}: X-naive reacquisition met the criterion at step 0, "
            f"before any reward for X (X-first {probe.counts['X']}, N-first "
            f"{probe.counts['N']} of {probe.episodes}, {row['exits']} exits); "
            "savings undefined, seed left out of the savings analysis "
            "(D24, deviation)"
        )


def _savings(result: Analysis, seed: int) -> None:
    naive = result.reacquisition.get((seed, XNAIVE))
    if naive is None or not result.baseline_ok.get(seed, False):
        return
    for arm in SAVINGS_ARMS:
        own = result.reacquisition.get((seed, arm))
        if own is None or (seed, arm) in result.excluded:
            continue
        result.savings[(seed, arm)] = {
            "T": own["T"],
            "T_xnaive": naive["T"],
            "censored": own["censored"],
            "censored_xnaive": naive["censored"],
            "S": 1 - Fraction(own["T"], naive["T"]),
        }


def _complete(result: Analysis, seed: int) -> bool:
    """Whether the seed has every input the confirmatory tests may need.

    An arm left out by the removal exclusion counts as complete for that arm, and so
    does savings for a seed whose X-naive baseline is left out.
    """

    def arm_done(arm: str, present: bool) -> bool:
        return (seed, arm) in result.end and (
            (seed, arm) in result.excluded or present
        )

    for arm in P3_ARMS:
        if not arm_done(arm, (seed, arm, CONFIRMATORY_FLOOR) in result.renewal):
            return False
    if not arm_done(RESURGENCE_ARM, seed in result.resurgence):
        return False
    if seed not in result.baseline_ok:
        return False
    if result.baseline_ok[seed]:
        if (seed, XNAIVE) not in result.reacquisition:
            return False
        for arm in P3_ARMS:
            if not arm_done(arm, (seed, arm) in result.reacquisition):
                return False
    return True


def _paired(
    seeds: Sequence[int], value: Callable[[int], Fraction | None]
) -> tuple[list[int], list[Fraction]]:
    pairs = [(s, value(s)) for s in seeds]
    kept = [(s, v) for s, v in pairs if v is not None]
    return [s for s, _ in kept], [v for _, v in kept]


def _test(
    name: str, measure: str, seeds: Sequence[int], value: Callable[[int], Any]
) -> Prediction:
    used, values = _paired(seeds, value)
    p = sign_flip_p(values) if values else Fraction(1)
    return Prediction(name, measure, used, values, p)


def _confirmatory(result: Analysis, seeds: Sequence[int]) -> None:
    """P1, P2, P3a and P3b, with P3's measure switched before the Holm correction."""

    def renewal(arm: str) -> Callable[[int], Fraction | None]:
        def value(s: int) -> Fraction | None:
            entry = result.renewal.get((s, arm, CONFIRMATORY_FLOOR))
            if entry is None or (s, arm) in result.excluded:
                return None
            return entry["score"]

        return value

    def savings(arm: str) -> Callable[[int], Fraction | None]:
        def value(s: int) -> Fraction | None:
            entry = result.savings.get((s, arm))
            return None if entry is None else entry["S"]

        return value

    def difference(f: Callable, g: Callable) -> Callable[[int], Fraction | None]:
        def value(s: int) -> Fraction | None:
            a, b = f(s), g(s)
            return None if a is None or b is None else a - b

        return value

    def resurgence(s: int) -> Fraction | None:
        entry = result.resurgence.get(s)
        if entry is None or (s, RESURGENCE_ARM) in result.excluded:
            return None
        return entry["score"]

    p1 = _test("P1", "AAB renewal score, abrupt", seeds, renewal("abrupt"))
    p2 = _test("P2", "resurgence score, dra", seeds, resurgence)
    if p1.values and p1.p <= ALPHA:
        result.p3_measure, measure = "renewal", renewal
        label = "AAB renewal: {} minus gradual"
    else:
        result.p3_measure, measure = "savings", savings
        label = "savings: S({}) - S(gradual)"
    gradual = measure("gradual")
    p3a = _test(
        "P3a", label.format("abrupt"), seeds, difference(measure("abrupt"), gradual)
    )
    p3b = _test(
        "P3b", label.format("reverse"), seeds, difference(measure("reverse"), gradual)
    )
    tests = [p1, p2, p3a, p3b]
    for test, adjusted in zip(tests, holm([t.p for t in tests]), strict=True):
        test.holm_p = adjusted
    result.tests = tests


# Tables


def _x(value: Fraction) -> float:
    return float(value)


def _ceiling_share(score: Fraction, ceiling: Mapping[str, Any] | None) -> float | str:
    """Renewal score / the same seed's no-removal X-preference on the same test floor.

    Empty without that evaluation, or when the ceiling is at or below CEILING_MIN.
    """
    if ceiling is None or ceiling["probe"].x_pref <= CEILING_MIN:
        return ""
    return _x(score / ceiling["probe"].x_pref)


def tables(result: Analysis) -> dict[str, list[dict[str, Any]]]:
    """The CSV tables, keyed by file stem."""
    end_rows = []
    for (seed, group), e in sorted(result.end.items()):
        probe = e["probe"]
        end_rows.append(
            {
                "seed": seed,
                "group": group,
                "floor": e["floor"],
                "steps": e["steps"],
                **probe.counts,
                "episodes": probe.episodes,
                "net": probe.net,
                "x_preference": _x(probe.x_pref),
                "exits": e["exits"],
                "removal_achieved": "" if e["achieved"] is None else e["achieved"],
                "excluded": (seed, group) in result.excluded,
            }
        )
    renewal_rows = []
    for (seed, group, floor), r in sorted(result.renewal.items()):
        end = result.end[(seed, group)]["probe"]
        ceiling = result.renewal.get((seed, CONTROL, floor))
        renewal_rows.append(
            {
                "seed": seed,
                "group": group,
                "test": r["test"],
                "floor": floor,
                **r["probe"].counts,
                "episodes": r["probe"].episodes,
                "net": r["probe"].net,
                "x_preference": _x(r["probe"].x_pref),
                "end_net": end.net,
                "end_x_preference": _x(end.x_pref),
                "score_net": r["probe"].net - end.net,
                "score": _x(r["score"]),
                "ceiling_x_preference": (
                    "" if ceiling is None else _x(ceiling["probe"].x_pref)
                ),
                "ceiling_share": _ceiling_share(r["score"], ceiling),
                "excluded": (seed, group) in result.excluded,
            }
        )
    resurgence_rows = []
    for seed, r in sorted(result.resurgence.items()):
        end = result.end[(seed, RESURGENCE_ARM)]["probe"]
        resurgence_rows.append(
            {
                "seed": seed,
                "steps": r["steps"],
                **r["probe"].counts,
                "episodes": r["probe"].episodes,
                "net": r["probe"].net,
                "x_preference": _x(r["probe"].x_pref),
                "end_net": end.net,
                "end_x_preference": _x(end.x_pref),
                "row0_matches_end": r["row0_matches"],
                "score_net": r["probe"].net - end.net,
                "score": _x(r["score"]),
                "excluded": (seed, RESURGENCE_ARM) in result.excluded,
            }
        )
    reacquisition_rows = [
        {"seed": seed, "group": group, "T": r["T"], "censored": r["censored"]}
        for (seed, group), r in sorted(result.reacquisition.items())
    ]
    savings_rows = [
        {
            "seed": seed,
            "group": arm,
            "T": s["T"],
            "T_xnaive": s["T_xnaive"],
            "censored": s["censored"],
            "censored_xnaive": s["censored_xnaive"],
            "savings": _x(s["S"]),
        }
        for (seed, arm), s in sorted(result.savings.items())
    ]
    return {
        "end_of_removal": end_rows,
        "renewal": renewal_rows,
        "resurgence": resurgence_rows,
        "reacquisition": reacquisition_rows,
        "savings": savings_rows,
    }


def write_tables(result: Analysis, out_dir: Path) -> list[Path]:
    """Write every table, header only when it has no rows yet."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    headers = {
        "end_of_removal": ["seed", "group", "floor", "steps", *OUTCOMES, "episodes"],
        "renewal": ["seed", "group", "test", "floor", *OUTCOMES, "episodes"],
        "resurgence": ["seed", "steps", *OUTCOMES, "episodes"],
        "reacquisition": ["seed", "group", "T", "censored"],
        "savings": ["seed", "group", "T", "T_xnaive", "savings"],
    }
    for name, rows in tables(result).items():
        path = out_dir / f"{name}.csv"
        fields = list(rows[0]) if rows else headers[name]
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fields)
            writer.writeheader()
            writer.writerows(rows)
        written.append(path)
    return written


# Summary


def _estimate(values: Sequence[Fraction], counts: bool) -> str:
    """Mean, 95% bootstrap interval and IQM, with counts of 300 for X-preference."""
    mean = float(sum(values) / len(values))
    low, high = bootstrap_ci(values)
    text = f"mean {mean:+.3f} [{low:+.3f}, {high:+.3f}], IQM {iqm(values):+.3f}"
    if counts:
        text += f" ({mean * PROBE_EPISODES:+.1f} of {PROBE_EPISODES})"
    return text


def _descriptives(result: Analysis) -> list[str]:
    """Every arm and measure over the seeds that have it, exclusions applied."""
    lines = []

    def add(label: str, values: list[Fraction], counts: bool = True) -> None:
        if values:
            estimate = _estimate(values, counts)
            lines.append(f"  {label:<38} n={len(values):<2} {estimate}")

    for group in REMOVAL_GROUPS:
        add(
            f"end of removal, {group}",
            [e["probe"].x_pref for (s, g), e in result.end.items() if g == group],
        )
    for group in REMOVAL_GROUPS:
        for floor in RENEWAL_FLOORS[group]:
            entries = [
                r
                for (s, g, f), r in result.renewal.items()
                if g == group and f == floor and (s, g) not in result.excluded
            ]
            if entries:
                add(
                    f"renewal {entries[0]['test']}, {group}",
                    [r["score"] for r in entries],
                )
    add(
        "resurgence, dra",
        [
            r["score"]
            for s, r in result.resurgence.items()
            if (s, RESURGENCE_ARM) not in result.excluded
        ],
    )
    for group in REACQUISITION_GROUPS:
        entries = [r for (s, g), r in result.reacquisition.items() if g == group]
        censored = sum(r["censored"] for r in entries)
        add(
            f"reacquisition T, {group} ({censored} censored)",
            [Fraction(r["T"]) for r in entries],
            counts=False,
        )
    for arm in SAVINGS_ARMS:
        add(
            f"savings, {arm}",
            [s["S"] for (seed, a), s in result.savings.items() if a == arm],
            counts=False,
        )
    return lines


def _missing_lines(result: Analysis) -> list[str]:
    lines = []
    for seed in sorted(result.missing):
        kinds = result.missing[seed]
        parts = []
        for kind, items in kinds.items():
            all_renewals = sum(map(len, RENEWAL_FLOORS.values()))
            if kind == "renewal" and len(items) == all_renewals:
                parts.append(f"renewal (all {len(items)} evaluations)")
            else:
                parts.append(f"{kind} ({', '.join(items)})")
        lines.append(f"  seed {seed}: " + "; ".join(parts))
    return lines


def summary(result: Analysis) -> str:
    """The printed report: data, exclusions, estimates and the confirmatory tests."""
    lines = ["Analysis (docs/analysis-plan.md)", ""]
    lines.append(f"Seeds found: {', '.join(map(str, result.seeds))}")
    lines.append(
        "Main acquisition met the criterion: "
        + (", ".join(map(str, result.valid_seeds)) or "none")
    )
    complete = ", ".join(map(str, result.complete_seeds)) or "none"
    lines.append(f"Seeds with complete data for the confirmatory tests: {complete}")
    lines += ["", "Missing or unfinished:"]
    lines += _missing_lines(result) or ["  nothing"]
    lines += ["", "Exclusions and notes:"]
    lines += [f"  {note}" for note in result.notes] or ["  none"]
    lines += ["", "Estimates over available seeds (X-preference units unless stated):"]
    lines += _descriptives(result) or ["  no data yet"]
    lines += ["", "Confirmatory tests (one-sided sign-flip, Holm, alpha = 0.05):"]
    if not result.tests:
        lines.append(
            f"  not enough seeds: {len(result.complete_seeds)} complete, "
            f"at least {MIN_SEEDS} needed"
        )
        return "\n".join(lines)
    seeds = ", ".join(map(str, result.complete_seeds[:MAX_SEEDS]))
    lines.append(f"  seeds used: {seeds}")
    lines.append(f"  P3 uses {result.p3_measure}")
    for t in result.tests:
        if not t.values:
            lines.append(f"  {t.name} ({t.measure}): no data")
            continue
        counts = t.measure.startswith(("AAB", "resurgence"))
        lines.append(
            f"  {t.name} ({t.measure}): n={len(t.values)}, "
            f"{_estimate(t.values, counts)}, p = {float(t.p):.4f} "
            f"({t.p.numerator}/{t.p.denominator}), Holm p = {float(t.holm_p):.4f}, "
            f"{'supported' if t.supported else 'not supported'}"
        )
    p3 = all(t.supported for t in result.tests[2:])
    lines.append(f"  P3 holds: {'yes' if p3 else 'no'} (both P3a and P3b rejected)")
    return "\n".join(lines)


# Renewal evaluations


def evaluate_renewal(
    runs_dir: Path = RUNS_DIR, experiment: Path = MAIN_EXPERIMENT
) -> list[Path]:
    """Evaluate every finished removal's final model on its test floors; no training."""
    import torch
    from stable_baselines3 import PPO

    from relapse.env import colour_assignment
    from relapse.evaluate import x_preference

    exp = load_experiment_config(experiment)
    torch.set_num_threads(int(exp["torch_threads"]))
    eval_seed = int(exp["evaluation"]["seed"])
    probe_set = exp["evaluation"]["probe_set"]
    probe_mazes = load_maze_set(probe_set)
    git = git_state(REPO_ROOT)
    written = []
    for seed in found_seeds(runs_dir):
        colours = colour_assignment(seed)
        for group in REMOVAL_GROUPS:
            removal = main_dir(runs_dir, seed, group, "removal")
            run = load_run(removal)
            todo = [
                floor
                for floor in RENEWAL_FLOORS[group]
                if not renewal_path(runs_dir, seed, group, floor).exists()
            ]
            if run is None or not todo:
                continue
            model_path = removal / MODEL_FILE
            model = PPO.load(model_path, device="cpu")
            for floor in todo:
                pref = x_preference(model, probe_mazes, floor, colours, seed=eval_seed)
                path = renewal_path(runs_dir, seed, group, floor)
                path.parent.mkdir(parents=True, exist_ok=True)
                write_json(
                    path,
                    {
                        "seed": seed,
                        "group": group,
                        "test": context_name(run.metadata["floor"], floor),
                        "floor": floor,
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
                print(f"{path}: X-preference {pref.x_preference:+.3f}", flush=True)
                written.append(path)
    return written


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("renewal", "report"))
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--experiment", type=Path, default=MAIN_EXPERIMENT)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.command == "renewal":
        evaluate_renewal(args.runs_dir, args.experiment)
        return
    result = analyse(args.runs_dir, args.experiment)
    for path in write_tables(result, args.out_dir):
        print(f"wrote {path}")
    print()
    print(summary(result))


if __name__ == "__main__":
    main()

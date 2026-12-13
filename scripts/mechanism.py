"""The phase 5 analysis of the networks, as fixed in docs/notebook.md (D28, D29).

init: rebuilds every seed's untrained network exactly as its main acquisition built it
(relapse.train.run_phase), evaluates it on floor A, and compares the result with row 0
(step 0) of that acquisition's eval.csv: X-, Y-, N- and none-first on probe-main, exits
on exit-only, and the path ratio to the last digit eval.csv records. A rebuilt network
passes if all six values equal its own seed's row 0 and no other seed's. Only then is it
saved, to runs/mechanism/init/seed<S>/model.zip; a file that already exists is kept.

The values are printed and written to runs/analysis/mechanism/init_check.csv, two rows
per seed: recorded (row 0 of eval.csv) and rebuilt, which also carries the verdicts. The
exit status is 1 if any seed fails. Nothing is trained, and no run is changed.

Usage:
    env -u PYTHONPATH .venv/bin/python scripts/mechanism.py init
"""

import argparse
import csv
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

os.environ["SDL_VIDEODRIVER"] = "dummy"
sys.dont_write_bytecode = True  # write nothing outside runs/, not even scripts/__pycache__
sys.path.insert(0, str(Path(__file__).resolve().parent))

import analyse as an
import torch
from stable_baselines3 import PPO

from relapse.callbacks import CHECKPOINT_DIR, MODEL_FILE
from relapse.env import colour_assignment, load_env_config
from relapse.evaluate import Competence, XPreference, competence, load_maze_set, x_preference
from relapse.rewards import build_vec_env, load_reward_config
from relapse.seeding import derive_seed
from relapse.train import (
    ENV_CONFIG,
    PPO_CONFIG,
    REWARD_CONFIG,
    VEC_CLASSES,
    load_experiment_config,
    load_ppo_config,
)

OUT_DIR = an.RUNS_DIR / "analysis" / "mechanism"
MECHANISM = "mechanism"  # folder under runs/ for the models this script saves
INIT = "init"
ACQUISITION = "acquisition"
INIT_CHECK_FILE = "init_check.csv"

# The init check: the eval.csv columns compared, and the columns of its table
CHECKED = (*an.OUTCOMES, "exits", "path_ratio")
RECORDED, REBUILT = "recorded", "rebuilt"
INIT_CHECK_FIELDS = ("seed", "source", *CHECKED, "own_match", "other_seeds_matched")
COLUMN_WIDTHS = (4, 8, 4, 4, 4, 4, 5, 18, 9, 19)  # of INIT_CHECK_FIELDS, when printed


# Models


def init_path(runs_dir: Path, seed: int) -> Path:
    """Where the checked rebuild of a seed's untrained network is saved."""
    return Path(runs_dir) / MECHANISM / INIT / f"seed{seed}" / MODEL_FILE


def model_paths(runs_dir: Path, seed: int) -> dict[str, Path]:
    """The 15 models per seed that D28 names, by stage.

    The last resurgence evaluation (100,352 steps) is also the phase's final model, so
    its path is the phase's model.zip.
    """
    resurgence = an.main_dir(runs_dir, seed, an.RESURGENCE_ARM, "resurgence")
    first = resurgence / CHECKPOINT_DIR / f"{an.RESURGENCE_STEPS:09d}"
    paths = {
        INIT: init_path(runs_dir, seed),
        "acquired": an.acquisition_dir(runs_dir, seed, an.ACQUIRED) / MODEL_FILE,
    }
    for group in an.REMOVAL_GROUPS:
        removal = an.main_dir(runs_dir, seed, group, "removal")
        paths[f"{group}_removal"] = removal / MODEL_FILE
    paths[f"{an.RESURGENCE_ARM}_resurgence_first"] = first / MODEL_FILE
    paths[f"{an.RESURGENCE_ARM}_resurgence_last"] = resurgence / MODEL_FILE
    for arm in an.ARMS_IN_A:
        reacquisition = an.main_dir(runs_dir, seed, arm, "reacquisition")
        paths[f"{arm}_reacquisition"] = reacquisition / MODEL_FILE
    xnaive = an.acquisition_dir(runs_dir, seed, an.XNAIVE)
    paths[f"{an.XNAIVE}_acquisition"] = xnaive / MODEL_FILE
    return paths


def rebuild_init(seed: int, experiment: Path = an.MAIN_EXPERIMENT) -> PPO:
    """The seed's untrained network, built in run_phase's order for a new acquisition.

    PPO seeds torch before it creates the policy, so the weights depend only on the
    training seed and the configuration. The closed environments are not needed again.
    """
    exp = load_experiment_config(experiment)
    env_cfg = load_env_config(ENV_CONFIG)
    ppo_cfg = load_ppo_config(PPO_CONFIG)
    reward_cfg = load_reward_config(REWARD_CONFIG)
    torch.set_num_threads(int(exp["torch_threads"]))
    train_seed = derive_seed(seed, an.ACQUIRED, ACQUISITION)
    vec_env = build_vec_env(
        env_cfg,
        reward_cfg,
        an.ACQUIRED,
        ACQUISITION,
        train_seed,
        int(ppo_cfg["n_envs"]),
        VEC_CLASSES[exp["vec_env"]],
        colour_assignment(seed),
    )
    try:
        return PPO(
            ppo_cfg["policy"],
            vec_env,
            device=ppo_cfg["device"],
            seed=train_seed,
            verbose=0,
            **ppo_cfg["kwargs"],
        )
    finally:
        vec_env.close()


def save_model(model: PPO, path: Path) -> None:
    """Save through a temporary file and a rename, so a crash leaves no half file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.zip")
    model.save(tmp)
    os.replace(tmp, path)


# The init check


def recorded_row(runs_dir: Path, seed: int) -> dict[str, str]:
    """The checked values of the seed's step-0 evaluation, as eval.csv stores them."""
    folder = an.acquisition_dir(runs_dir, seed, an.ACQUIRED)
    run = an.load_run(folder)
    if run is None:
        raise FileNotFoundError(f"No finished acquisition in {folder}")
    row = run.evals[0]
    if int(row["steps"]) != 0 or row["floor"] != an.ACQUISITION_FLOOR:
        raise ValueError(
            f"{folder}: the first evaluation is at step {row['steps']} on floor "
            f"{row['floor']}, not at step 0 on floor {an.ACQUISITION_FLOOR}"
        )
    return {key: row[key] for key in CHECKED}


def checked_values(pref: XPreference, comp: Competence) -> dict[str, str]:
    """The same values from a new evaluation, as CsvLog would write them.

    CsvLog leaves the formatting to the csv module, which writes an int with str and a
    float with repr; the callback writes a missing path ratio as an empty string.
    """
    ratio = "" if comp.path_ratio is None else repr(comp.path_ratio)
    counts = {key: str(pref.counts[key]) for key in an.OUTCOMES}
    return {**counts, "exits": str(comp.exits), "path_ratio": ratio}


def matching_seeds(
    values: Mapping[str, str], recorded: Mapping[int, Mapping[str, str]]
) -> list[int]:
    """The seeds whose row 0 equals ``values`` in every checked column."""
    return [
        seed
        for seed, row in recorded.items()
        if all(row[key] == values[key] for key in CHECKED)
    ]


def _table_line(values: Sequence[Any]) -> str:
    pairs = zip(values, COLUMN_WIDTHS, strict=True)
    return "  ".join(f"{value!s:>{width}}" for value, width in pairs)


def check_init(
    runs_dir: Path = an.RUNS_DIR,
    experiment: Path = an.MAIN_EXPERIMENT,
    out_dir: Path = OUT_DIR,
) -> bool:
    """Rebuild, evaluate and compare every seed's init, save those that pass, and say
    whether all of them did."""
    exp = load_experiment_config(experiment)
    evaluation = exp["evaluation"]
    eval_seed = int(evaluation["seed"])
    probe_mazes = load_maze_set(evaluation["probe_set"])
    exit_mazes = load_maze_set(evaluation["exit_set"])
    floor = an.ACQUISITION_FLOOR
    recorded = {seed: recorded_row(runs_dir, seed) for seed in exp["seeds"]}

    rows: list[dict[str, Any]] = []
    notes: list[str] = []
    failed: list[int] = []
    print(_table_line(INIT_CHECK_FIELDS), flush=True)
    for seed in exp["seeds"]:
        model = rebuild_init(seed, experiment)
        colours = colour_assignment(seed)
        pref = x_preference(model, probe_mazes, floor, colours, seed=eval_seed)
        comp = competence(model, exit_mazes, floor, seed=eval_seed)
        rebuilt = checked_values(pref, comp)
        matches = matching_seeds(rebuilt, recorded)
        own = seed in matches
        others = [other for other in matches if other != seed]
        verdict = {
            "own_match": "yes" if own else "no",
            "other_seeds_matched": ";".join(map(str, others)) or "none",
        }
        blank = dict.fromkeys(verdict, "")
        for row in (
            {"seed": seed, "source": RECORDED, **recorded[seed], **blank},
            {"seed": seed, "source": REBUILT, **rebuilt, **verdict},
        ):
            rows.append(row)
            print(_table_line([row[key] for key in INIT_CHECK_FIELDS]), flush=True)

        path = init_path(runs_dir, seed)
        if not own or others:
            failed.append(seed)
            note = f"seed {seed}: FAILED, not saved"
            if path.exists():
                note += f"; {path} is from an earlier run and must not be used"
        elif path.exists():
            note = f"seed {seed}: passed; kept the existing {path}"
        else:
            save_model(model, path)
            note = f"seed {seed}: passed; saved {path}"
        notes.append(note)

    out_dir.mkdir(parents=True, exist_ok=True)
    table = out_dir / INIT_CHECK_FILE
    with table.open("w", newline="") as f:
        writer = csv.DictWriter(f, INIT_CHECK_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print()
    print("\n".join(notes))
    print(f"wrote {table}")
    print(f"{len(recorded) - len(failed)} of {len(recorded)} seeds passed")
    return not failed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("init",))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run one command and return the exit status."""
    parse_args(argv)  # init is the only command so far
    return 0 if check_init() else 1


if __name__ == "__main__":
    sys.exit(main())

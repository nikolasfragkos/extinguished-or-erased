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

record: saves the 512-unit layer's activations of every model the spec names, on the
first observation of every maze in probe-train, probe-test and ablation-rank, to
runs/mechanism/activations/seed<S>/<stage>.npz with a JSON file beside it. The arrays
are named <set>_<condition>, such as probe-test_hideX_A; <set>_layout and <set>_rotation
give the image order. A model whose file exists is skipped.

probes: computes all four layers of each model, checks the 512-unit layer against the
recorded file, and fits the spec's three linear probes per layer. It appends 12 rows per
model to runs/analysis/mechanism/probes_seed<S>.csv and saves the X and N response
vectors to runs/mechanism/responses/seed<S>/<stage>.npz. A model already in the CSV is
skipped. It needs record's files, made with the same --threads, because the two must
agree to the last bit. No estimate, interval or contrast is computed.

ablate: sets units of the 512-unit layer to 0 and evaluates the model on ablation-test
and exit-only, in its removal floor, for the five removal arms and, as the positive
control, the acquired model. The targeted units are those whose X response grew most
during removal (for the acquired model, its largest X responses), read from record's
ablation-rank arrays; 10 random sets of each size are the comparison. It appends one row
per evaluation, 204 per seed, to runs/analysis/mechanism/ablation_seed<S>.csv and skips
rows already there. --models takes removal_<arm> and acquired.

report: turns the outputs of probes into the spec's estimates over the ten seeds, with
analyse.py's bootstrap interval, IQM and sign-flip test, and prints a summary. It stops
if a seed or stage is missing or a fit did not converge. Everything is exploratory.
Written to runs/analysis/mechanism/:
    probes_summary.csv     accuracy and log-loss per stage, layer and probe, and each
                           minus init
    contrasts.csv          the primary probe contrast, abrupt minus init, and the
                           context check, with their p-values, readings and seed values
    x_minus_n.csv          X probe minus N probe, per stage and layer
    x_response.csv         the X response's length relative to N's, and its cosine with
                           the acquired X response
    relearning_seed1.csv   seed 1's relearning, checkpoint by checkpoint (descriptive)
    ablation.csv           per model and size, the estimates over seeds and the outcome
    ablation_by_seed.csv   the same changes seed by seed, with every random set's
The last two need all ten ablation files; otherwise that section lists what is missing.

--stages takes stage names or prefixes. A full name selects that stage alone, so
removal_abrupt leaves out removal_abrupt_b. Several processes may share a seed if their
stages differ. The stages: init, acquired, removal_<group>, resurgence_10240,
resurgence_100352, reacquired_<arm>, xnaive and, for seed 1 only, relearn_<arm>_<steps>.

Usage:
    python scripts/mechanism.py init
    python scripts/mechanism.py record \\
        [--seeds S ...] [--stages STAGE ...] [--threads N]
    python scripts/mechanism.py probes \\
        [--seeds S ...] [--stages STAGE ...] [--threads N]
    python scripts/mechanism.py ablate \\
        [--seeds S ...] [--models MODEL ...] [--threads N]
    python scripts/mechanism.py report
"""

import argparse
import csv
import fcntl
import math
import os
import sys
import time
import warnings
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, NamedTuple

os.environ["SDL_VIDEODRIVER"] = "dummy"
sys.dont_write_bytecode = True  # write nothing outside runs/, not even scripts/__pycache__
sys.path.insert(0, str(Path(__file__).resolve().parent))

import analyse as an
import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.preprocessing import preprocess_obs
from threadpoolctl import threadpool_limits

from relapse.callbacks import (
    CHECKPOINT_DIR,
    MODEL_FILE,
    file_sha256,
    git_state,
    read_json,
    write_json,
)
from relapse.env import RelapseMaze, colour_assignment, load_env_config
from relapse.evaluate import (
    PROBE_ROLES,
    Competence,
    XPreference,
    competence,
    load_maze_set,
    rotate_roles,
    x_preference,
)
from relapse.layouts import PROBE_OBJECTS, Layout
from relapse.rewards import build_vec_env, load_reward_config, phase_spec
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

# The models (D28, D29)
RESURGENCE_LAST_STEPS = 100_352
CLIPS = "clips"  # seed 1's reacquisitions, re-run with every checkpoint kept
CLIPS_SEED = 1


class StageModel(NamedTuple):
    """A model the spec names: its stage, its file and the floor it last trained on."""

    stage: str
    path: Path
    floor: str


class Condition(NamedTuple):
    """How every maze of a set is drawn: the floor, and the role hidden, if any."""

    floor: str
    hidden: str | None = None

    @property
    def name(self) -> str:
        shown = "shown" if self.hidden is None else f"hide{self.hidden}"
        return f"{shown}_{self.floor}"


# The inputs: each set's conditions. ablation-rank needs both removal floors
PROBE_TRAIN, PROBE_TEST, ABLATION_RANK = "probe-train", "probe-test", "ablation-rank"
PROBE_CONDITIONS = (
    Condition("A"),
    Condition("B"),
    Condition("C"),
    Condition("A", "X"),
    Condition("A", "N"),
)
RANK_CONDITIONS = (
    Condition("A"),
    Condition("A", "X"),
    Condition("B"),
    Condition("B", "X"),
)
INPUTS = {
    PROBE_TRAIN: PROBE_CONDITIONS,
    PROBE_TEST: PROBE_CONDITIONS,
    ABLATION_RANK: RANK_CONDITIONS,
}
ROTATIONS = len(PROBE_OBJECTS)
IMAGE_SHAPE = (3, 64, 64)
HIDDEN_PIXELS = 16  # an object is a 4x4 square

# The layers, each after its ReLU and flattened, with their unit counts
FC = "fc512"
LAYER_UNITS = {"conv1": 7200, "conv2": 2304, "conv3": 1024, FC: 512}
# Changing the batch size can change the last bits, so record and probes share it
BATCH_SIZE = 256
LOGIT_IMAGES = 32
LOGIT_ATOL = 1e-4  # the two sides run in different batch sizes, so not bit for bit
ACTIVATIONS, RESPONSES = "activations", "responses"  # folders under runs/mechanism/

# The probes: the conditions told apart, in the order of their class labels
PROBES = {
    "x_presence": (Condition("A", "X"), Condition("A")),
    "n_presence": (Condition("A", "N"), Condition("A")),
    "context": (Condition("A"), Condition("B"), Condition("C")),
}
PROBE_C = 1.0
PROBE_MAX_ITER = 5000
PROBE_FIELDS = (
    "seed",
    "stage",
    "floor",
    "layer",
    "probe",
    "n_features",
    "train_acc",
    "test_acc",
    "test_logloss",
    "n_iter",
    "converged",
)
ROWS_PER_MODEL = len(LAYER_UNITS) * len(PROBES)

# The report
X_PROBE, N_PROBE, CONTEXT_PROBE = PROBES
CEILING = Fraction(99, 100)  # at or above it, trained and init are both at ceiling
CHANCE = Fraction(1, len(PROBES[CONTEXT_PROBE]))
REPORT_LABEL = "exploratory"  # starts every printed line

# The ablation: the models and their numbers in the random sets' seeds (D28)
ACQUIRED_STAGE = "acquired"
ABLATION_ARMS = {
    "removal_abrupt": 0,
    "removal_dra": 1,
    "removal_gradual": 2,
    "removal_reverse": 3,
    "removal_abrupt_b": 4,
    ACQUIRED_STAGE: 5,
}
ABLATION_TEST = "ablation-test"
ABLATION_SIZES = (5, 26, 51)  # 1, 5 and 10% of the 512 units
RANDOM_SETS = 10
REFERENCE, TARGETED, RANDOM = "none", "targeted", "random"  # the kinds of evaluation
ABLATION_FIELDS = (
    "seed",
    "model",
    "floor",
    "kind",
    "size",
    "set_index",
    "units",
    *an.OUTCOMES,
    "exits",
    "path_ratio",
)
PRIMARY_ABLATION = ("removal_abrupt", 26)
MIN_MEAN_EXITS = 90  # of 100; below it, navigation is broken


# Models


def init_path(runs_dir: Path, seed: int) -> Path:
    """Where the checked rebuild of a seed's untrained network is saved."""
    return Path(runs_dir) / MECHANISM / INIT / f"seed{seed}" / MODEL_FILE


def seed_models(runs_dir: Path, seed: int) -> list[StageModel]:
    """Every model D28 and D29 name for a seed, in order; all of them must exist.

    15 per seed, and for seed 1 also the checkpoints of its re-run reacquisitions,
    without step 0 (the removal model) and the last one (the reacquired model).
    """
    start = an.ACQUISITION_FLOOR
    reward_cfg = load_reward_config(REWARD_CONFIG)
    models = [
        StageModel(INIT, init_path(runs_dir, seed), start),
        StageModel(
            "acquired",
            an.acquisition_dir(runs_dir, seed, an.ACQUIRED) / MODEL_FILE,
            start,
        ),
    ]
    for group in an.REMOVAL_GROUPS:
        path = an.main_dir(runs_dir, seed, group, "removal") / MODEL_FILE
        floor = phase_spec(reward_cfg, group, "removal").floor
        models.append(StageModel(f"removal_{group}", path, floor))
    resurgence = an.main_dir(runs_dir, seed, an.RESURGENCE_ARM, "resurgence")
    for steps in (an.RESURGENCE_STEPS, RESURGENCE_LAST_STEPS):
        path = resurgence / CHECKPOINT_DIR / f"{steps:09d}" / MODEL_FILE
        models.append(StageModel(f"resurgence_{steps}", path, start))
    for arm in an.ARMS_IN_A:
        path = an.main_dir(runs_dir, seed, arm, "reacquisition") / MODEL_FILE
        models.append(StageModel(f"reacquired_{arm}", path, start))
    xnaive = an.acquisition_dir(runs_dir, seed, an.XNAIVE) / MODEL_FILE
    models.append(StageModel("xnaive", xnaive, start))
    if seed == CLIPS_SEED:
        models += _relearn_models(runs_dir)

    missing = [str(model.path) for model in models if not model.path.exists()]
    if missing:
        raise FileNotFoundError(f"Seed {seed} lacks models: {', '.join(missing)}")
    last = resurgence / CHECKPOINT_DIR / f"{RESURGENCE_LAST_STEPS:09d}" / MODEL_FILE
    if file_sha256(last) != file_sha256(resurgence / MODEL_FILE):
        raise ValueError(f"{last} is not the final model of {resurgence}")
    return models


def _relearn_models(runs_dir: Path) -> list[StageModel]:
    """Seed 1's reacquisition checkpoints between step 0 and the last one (D29).

    Every run must have kept one checkpoint per evaluation in its eval.csv.
    """
    models = []
    for arm in an.ARMS_IN_A:
        run = Path(runs_dir) / CLIPS / f"seed{CLIPS_SEED}" / arm / "reacquisition"
        finished = an.load_run(run)
        if finished is None:
            raise FileNotFoundError(f"No finished run in {run}")
        steps = sorted(int(path.name) for path in (run / CHECKPOINT_DIR).iterdir())
        if 0 not in steps:
            raise ValueError(f"{run} has no checkpoint at step 0")
        evaluated = [int(row["steps"]) for row in finished.evals]
        if steps != evaluated:
            raise ValueError(f"{run} has checkpoints at {steps}, evaluations at {evaluated}")
        for step in steps[1:-1]:
            path = run / CHECKPOINT_DIR / f"{step:09d}" / MODEL_FILE
            stage = f"relearn_{arm}_{step}"
            models.append(StageModel(stage, path, an.ACQUISITION_FLOOR))
    return models


def select_models(
    runs_dir: Path, seeds: Sequence[int], patterns: Sequence[str] | None
) -> dict[int, list[StageModel]]:
    """Each seed's models whose stage is named, or starts with a given prefix.

    A pattern that is a whole stage name selects only that stage. One that selects
    nothing in any of the seeds is an error.
    """
    models = {seed: seed_models(runs_dir, seed) for seed in seeds}
    if patterns is None:
        return models
    names = {model.stage for listed in models.values() for model in listed}
    chosen: set[str] = set()
    for pattern in patterns:
        hits = {pattern} & names or {name for name in names if name.startswith(pattern)}
        if not hits:
            raise ValueError(f"No stage of seeds {list(seeds)} matches {pattern!r}")
        chosen |= hits
    return {
        seed: [model for model in listed if model.stage in chosen]
        for seed, listed in models.items()
    }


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


# Inputs


def input_key(maze_set: str, condition: Condition) -> str:
    return f"{maze_set}_{condition.name}"


def render_set(
    env: RelapseMaze, mazes: Sequence[Layout], conditions: Sequence[Condition]
) -> dict[Condition, np.ndarray]:
    """First observations of every maze in its three colour rotations, per condition.

    Image i shows maze i // 3 in rotation i % 3.
    """
    images = {}
    for condition in conditions:
        hide = [] if condition.hidden is None else [condition.hidden]
        stack = np.empty((len(mazes) * ROTATIONS, *IMAGE_SHAPE), dtype=np.uint8)
        for index, maze in enumerate(mazes):
            for r in range(ROTATIONS):
                options = {
                    "layout": rotate_roles(maze, r),
                    "floor": condition.floor,
                    "hide": hide,
                }
                obs, _ = env.reset(options=options)
                if obs.shape != IMAGE_SHAPE or obs.dtype != np.uint8:
                    raise ValueError(f"Image is {obs.shape} {obs.dtype}")
                stack[index * ROTATIONS + r] = obs
        images[condition] = stack
    return images


def _changed_pixels(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Per image, the pixel positions where any colour channel differs."""
    return (first != second).any(axis=1)


def check_images(
    images: Mapping[Condition, np.ndarray],
    floor_rgb: Mapping[str, tuple[int, int, int]],
) -> None:
    """Hiding an object must change 16 pixels, and changing the floor only the floor."""

    def is_floor(condition: Condition) -> np.ndarray:
        colour = np.array(floor_rgb[condition.floor], dtype=np.uint8)
        return (images[condition] == colour[None, :, None, None]).all(axis=1)

    for condition, stack in images.items():
        if condition.hidden is not None:
            shown = images[Condition(condition.floor)]
            changed = _changed_pixels(shown, stack).sum(axis=(1, 2))
            if (changed != HIDDEN_PIXELS).any():
                raise ValueError(
                    f"{condition.name}: hiding {condition.hidden} changes "
                    f"{sorted(set(changed.tolist()))} pixels, not {HIDDEN_PIXELS}"
                )
        base = condition._replace(floor=an.ACQUISITION_FLOOR)
        if condition != base:
            floor = is_floor(base)
            changed = _changed_pixels(images[base], stack)
            same = np.array_equal(changed, floor)
            if not same or not np.array_equal(is_floor(condition), floor):
                raise ValueError(f"{condition.name} and {base.name} differ off the floor")


def render_inputs(seed: int, maze_sets: Sequence[str]) -> dict[str, np.ndarray]:
    """The checked images of the named sets, with the seed's colours, by input key."""
    env = RelapseMaze(
        load_env_config(ENV_CONFIG),
        an.ACQUISITION_FLOOR,
        PROBE_ROLES,
        colour_assignment(seed),
    )
    inputs = {}
    for maze_set in maze_sets:
        images = render_set(env, load_maze_set(maze_set), INPUTS[maze_set])
        check_images(images, env.floor_rgb)
        for condition, stack in images.items():
            inputs[input_key(maze_set, condition)] = stack
    return inputs


def image_order(maze_set: str) -> dict[str, np.ndarray]:
    """The maze index and colour rotation of each image, the same for all conditions."""
    count = len(load_maze_set(maze_set))
    return {
        f"{maze_set}_layout": np.repeat(np.arange(count), ROTATIONS),
        f"{maze_set}_rotation": np.tile(np.arange(ROTATIONS), count),
    }


# Activations


def set_threads(threads: int) -> None:
    """Limit torch, and the BLAS and OpenMP pools that scikit-learn uses."""
    torch.set_num_threads(threads)
    threadpool_limits(limits=threads)


def load_policy(path: Path) -> ActorCriticPolicy:
    """The model's policy in evaluation mode; actor and critic must share features."""
    policy = PPO.load(path, device="cpu").policy
    extractor = policy.features_extractor
    if not (
        policy.share_features_extractor
        and policy.pi_features_extractor is extractor
        and policy.vf_features_extractor is extractor
    ):
        raise ValueError(f"{path}: actor and critic do not share a feature extractor")
    policy.set_training_mode(False)
    return policy


def layer_modules(policy: ActorCriticPolicy) -> dict[str, torch.nn.Module]:
    """The modules whose outputs are the four layers: each one is a ReLU's output."""
    extractor = policy.features_extractor
    relus = [module for module in extractor.cnn if isinstance(module, torch.nn.ReLU)]
    if not isinstance(extractor.linear[-1], torch.nn.ReLU):
        raise ValueError("The 512-unit layer does not end in a ReLU")
    return dict(zip(LAYER_UNITS, [*relus, extractor.linear], strict=True))


def layer_activations(
    policy: ActorCriticPolicy, images: np.ndarray, layers: Sequence[str]
) -> dict[str, np.ndarray]:
    """float32 activations (images x units) of the layers, preprocessed as the policy
    does."""
    captured: dict[str, torch.Tensor] = {}

    def keep(layer: str) -> Any:
        def hook(module: torch.nn.Module, args: Any, output: torch.Tensor) -> None:
            captured[layer] = output

        return hook

    modules = layer_modules(policy)
    out = {
        layer: np.empty((len(images), LAYER_UNITS[layer]), dtype=np.float32)
        for layer in layers
    }
    handles = [modules[layer].register_forward_hook(keep(layer)) for layer in layers]
    try:
        with torch.no_grad():
            for start in range(0, len(images), BATCH_SIZE):
                batch = slice(start, start + BATCH_SIZE)
                obs, _ = policy.obs_to_tensor(images[batch])
                policy.features_extractor(
                    preprocess_obs(
                        obs,
                        policy.observation_space,
                        normalize_images=policy.normalize_images,
                    )
                )
                for layer in layers:
                    out[layer][batch] = captured[layer].flatten(1).numpy()
    finally:
        for handle in handles:
            handle.remove()
    return out


def check_logits(
    policy: ActorCriticPolicy, images: np.ndarray, features: np.ndarray
) -> None:
    """The recorded 512 values must give the policy's own action logits.

    The policy's distribution holds normalised logits, so action_net's are normalised
    the same way before they are compared.
    """
    with torch.no_grad():
        obs, _ = policy.obs_to_tensor(images[:LOGIT_IMAGES])
        own = policy.get_distribution(obs).distribution.logits
        raw = policy.action_net(torch.from_numpy(features[:LOGIT_IMAGES]))
        rebuilt = torch.log_softmax(raw, dim=-1)
    if not torch.allclose(rebuilt, own, atol=LOGIT_ATOL):
        gap = float((rebuilt - own).abs().max())
        raise ValueError(f"The 512-unit layer misses the policy's logits by {gap:.2e}")


def save_arrays(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    """Compressed npz through a temporary file, so a crash leaves no half file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)


def activation_path(runs_dir: Path, seed: int, stage: str) -> Path:
    return Path(runs_dir) / MECHANISM / ACTIVATIONS / f"seed{seed}" / f"{stage}.npz"


def response_path(runs_dir: Path, seed: int, stage: str) -> Path:
    return Path(runs_dir) / MECHANISM / RESPONSES / f"seed{seed}" / f"{stage}.npz"


def record_model(
    model: StageModel,
    inputs: Mapping[str, np.ndarray],
    order: Mapping[str, np.ndarray],
    path: Path,
    details: Mapping[str, Any],
) -> None:
    """Save one model's 512-layer activations; the JSON comes first, so that an npz
    file always has one."""
    policy = load_policy(model.path)
    arrays = {
        key: layer_activations(policy, images, [FC])[FC]
        for key, images in inputs.items()
    }
    key = input_key(PROBE_TEST, Condition(an.ACQUISITION_FLOOR))
    check_logits(policy, inputs[key], arrays[key])
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(
        path.with_suffix(".json"),
        {
            **details,
            "stage": model.stage,
            "floor": model.floor,
            "model": str(model.path),
            "model_sha256": file_sha256(model.path),
        },
    )
    save_arrays(path, {**arrays, **order})


def record(
    seeds: Sequence[int],
    stages: Sequence[str] | None,
    threads: int,
    runs_dir: Path = an.RUNS_DIR,
) -> None:
    """Record every selected model that has no file yet."""
    set_threads(threads)
    git = git_state(an.REPO_ROOT)
    order: dict[str, np.ndarray] = {}
    for maze_set in INPUTS:
        order.update(image_order(maze_set))
    for seed, models in select_models(runs_dir, seeds, stages).items():
        inputs: dict[str, np.ndarray] = {}
        for model in models:
            path = activation_path(runs_dir, seed, model.stage)
            if path.exists():
                print(f"seed {seed}  {model.stage:<24}  skipped, exists", flush=True)
                continue
            if not inputs:
                inputs = render_inputs(seed, list(INPUTS))
            start = time.perf_counter()
            details = {"seed": seed, "threads": threads, "git": git}
            record_model(model, inputs, order, path, details)
            seconds = time.perf_counter() - start
            print(f"seed {seed}  {model.stage:<24}  {seconds:6.1f} s", flush=True)


# Probes


def fit_probe(
    train: Sequence[np.ndarray], test: Sequence[np.ndarray]
) -> dict[str, int | float | bool]:
    """Fit the spec's classifier on one array per class and score it on the test ones.

    L2 is LogisticRegression's default penalty. The fit is in float64. It counts as
    converged if scikit-learn gives no ConvergenceWarning, which covers the iteration
    limit and a failed line search.
    """

    def stack(classes: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        labels = np.repeat(np.arange(len(classes)), [len(c) for c in classes])
        return np.concatenate(classes, dtype=np.float64), labels

    train_x, train_y = stack(train)
    test_x, test_y = stack(test)
    scaler = StandardScaler(copy=False)
    train_x = scaler.fit_transform(train_x)
    test_x = scaler.transform(test_x)
    classifier = LogisticRegression(
        C=PROBE_C, solver="lbfgs", max_iter=PROBE_MAX_ITER
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        classifier.fit(train_x, train_y)
    failures = [w for w in caught if issubclass(w.category, ConvergenceWarning)]
    for other in caught:
        if other not in failures:
            warnings.warn(other.message, stacklevel=2)
    test_p = classifier.predict_proba(test_x)
    return {
        "n_features": train_x.shape[1],
        "train_acc": float(classifier.score(train_x, train_y)),
        "test_acc": float(classifier.score(test_x, test_y)),
        "test_logloss": float(log_loss(test_y, test_p, labels=classifier.classes_)),
        "n_iter": int(classifier.n_iter_.max()),
        "converged": not failures,
    }


def responses(features: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The X and N response vectors: mean all shown minus mean hidden, on probe-test."""

    def mean(condition: Condition) -> np.ndarray:
        return features[input_key(PROBE_TEST, condition)].mean(axis=0, dtype=np.float64)

    floor = an.ACQUISITION_FLOOR
    shown = mean(Condition(floor))
    return {
        "x_response": shown - mean(Condition(floor, "X")),
        "n_response": shown - mean(Condition(floor, "N")),
    }


def check_recorded(path: Path, features: Mapping[str, np.ndarray]) -> None:
    """The recomputed 512-layer activations must equal the recorded ones exactly."""
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run record first")
    with np.load(path) as saved:
        wrong = [key for key in features if not np.array_equal(saved[key], features[key])]
    if wrong:
        raise ValueError(
            f"{path} differs from the recomputed activations in {wrong}; its JSON file "
            "gives the model and the --threads it was recorded with"
        )


def probe_model(
    model: StageModel, inputs: Mapping[str, np.ndarray], runs_dir: Path, seed: int
) -> list[dict[str, Any]]:
    """Check the recorded file, save the responses and fit every layer's probes."""
    policy = load_policy(model.path)
    activations = {
        key: layer_activations(policy, images, list(LAYER_UNITS))
        for key, images in inputs.items()
    }
    features = {key: layers[FC] for key, layers in activations.items()}
    key = input_key(PROBE_TEST, Condition(an.ACQUISITION_FLOOR))
    check_logits(policy, inputs[key], features[key])
    check_recorded(activation_path(runs_dir, seed, model.stage), features)
    save_arrays(response_path(runs_dir, seed, model.stage), responses(features))

    rows = []
    for layer in LAYER_UNITS:
        for probe, conditions in PROBES.items():
            train, test = (
                [activations[input_key(name, c)][layer] for c in conditions]
                for name in (PROBE_TRAIN, PROBE_TEST)
            )
            rows.append(
                {
                    "seed": seed,
                    "stage": model.stage,
                    "floor": model.floor,
                    "layer": layer,
                    "probe": probe,
                    **fit_probe(train, test),
                }
            )
    return rows


def has_rows(table: Path, stage: str) -> bool:
    """Whether the stage is already in the CSV; a partial or double entry is an error."""
    if not table.exists():
        return False
    with table.open(newline="") as f:
        count = sum(row["stage"] == stage for row in csv.DictReader(f))
    if count not in (0, ROWS_PER_MODEL):
        raise ValueError(f"{table} has {count} rows for {stage}, not {ROWS_PER_MODEL}")
    return count > 0


def append_rows(
    table: Path,
    rows: Sequence[Mapping[str, Any]],
    fields: Sequence[str] = PROBE_FIELDS,
) -> None:
    """Append rows under a lock, as other processes may share the file."""
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("a", newline="") as f:
        fcntl.flock(f, fcntl.LOCK_EX)  # released when the file closes
        writer = csv.DictWriter(f, fields)
        if os.fstat(f.fileno()).st_size == 0:
            writer.writeheader()
        writer.writerows(rows)


def probes(
    seeds: Sequence[int],
    stages: Sequence[str] | None,
    threads: int,
    runs_dir: Path = an.RUNS_DIR,
    out_dir: Path = OUT_DIR,
) -> None:
    """Fit the probes of every selected model that is not in its seed's CSV yet."""
    set_threads(threads)
    for seed, models in select_models(runs_dir, seeds, stages).items():
        table = out_dir / f"probes_seed{seed}.csv"
        inputs: dict[str, np.ndarray] = {}
        for model in models:
            if has_rows(table, model.stage):
                print(f"seed {seed}  {model.stage:<24}  skipped, in CSV", flush=True)
                continue
            if not inputs:
                inputs = render_inputs(seed, [PROBE_TRAIN, PROBE_TEST])
            start = time.perf_counter()
            rows = probe_model(model, inputs, runs_dir, seed)
            append_rows(table, rows)
            seconds = time.perf_counter() - start
            converged = sum(row["converged"] for row in rows)
            print(
                f"seed {seed}  {model.stage:<24}  {seconds:6.1f} s  "
                f"{converged} of {len(rows)} fits converged",
                flush=True,
            )


# Ablation


class UnitSet(NamedTuple):
    """The units one evaluation zeroes; REFERENCE zeroes none."""

    kind: str
    size: int
    set_index: int
    units: list[int]

    @property
    def key(self) -> tuple[str, int, int]:
        return self.kind, self.size, self.set_index

    @property
    def text(self) -> str:
        return " ".join(map(str, self.units))


def recorded_x_response(
    runs_dir: Path, seed: int, model: StageModel, floor: str
) -> np.ndarray:
    """Each 512-layer unit's mean activation over ablation-rank, X shown minus hidden."""
    path = activation_path(runs_dir, seed, model.stage)
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run record first")
    details = read_json(path.with_suffix(".json"))
    if details["model_sha256"] != file_sha256(model.path):
        raise ValueError(f"{path} was recorded from another model than {model.path}")
    with np.load(path) as saved:
        shown, hidden = (
            saved[input_key(ABLATION_RANK, condition)].mean(axis=0, dtype=np.float64)
            for condition in (Condition(floor), Condition(floor, "X"))
        )
    return shown - hidden


def rank_units(runs_dir: Path, seed: int, model: StageModel) -> np.ndarray:
    """All units, most targeted first, with ties in index order.

    A removal arm's units are ranked by the growth of their X response since
    acquisition, in the removal floor; the acquired model's by the response itself.
    """
    response = recorded_x_response(runs_dir, seed, model, model.floor)
    if model.stage != ACQUIRED_STAGE:
        path = an.acquisition_dir(runs_dir, seed, an.ACQUIRED) / MODEL_FILE
        acquired = StageModel(ACQUIRED_STAGE, path, an.ACQUISITION_FLOOR)
        response = response - recorded_x_response(
            runs_dir, seed, acquired, model.floor
        )
    return np.argsort(-response, kind="stable")


def unit_sets(seed: int, stage: str, ranking: np.ndarray) -> list[UnitSet]:
    """The 34 evaluations of a model: the reference, then the targeted units and the
    random sets of each size. One generator per size draws its sets in order."""
    sets = [UnitSet(REFERENCE, 0, 0, [])]
    for size in ABLATION_SIZES:
        sets.append(UnitSet(TARGETED, size, 0, ranking[:size].tolist()))
        rng = np.random.default_rng([seed, ABLATION_ARMS[stage], size])
        for i in range(RANDOM_SETS):
            units = rng.choice(LAYER_UNITS[FC], size, replace=False)
            sets.append(UnitSet(RANDOM, size, i, units.tolist()))
    return sets


@contextmanager
def zeroed(policy: ActorCriticPolicy, units: Sequence[int]) -> Iterator[None]:
    """Set units of the 512-unit layer to 0, after its ReLU, until the block ends."""
    index = torch.as_tensor(units, dtype=torch.long)

    def hook(module: torch.nn.Module, args: Any, output: torch.Tensor) -> torch.Tensor:
        output = output.clone()
        output[:, index] = 0
        return output

    handle = layer_modules(policy)[FC].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def check_hook(policy: ActorCriticPolicy, images: np.ndarray) -> None:
    """With no units chosen, the hook must leave the action logits exactly as they are."""

    def logits() -> torch.Tensor:
        with torch.no_grad():
            obs, _ = policy.obs_to_tensor(images)
            return policy.get_distribution(obs).distribution.logits

    own = logits()
    with zeroed(policy, []):
        hooked = logits()
    if not torch.equal(own, hooked):
        raise ValueError("The ablation hook changes the logits with no units chosen")


def ablation_rows(table: Path) -> dict[tuple[str, str, int, int], dict[str, str]]:
    """The rows of one seed's CSV by model, kind, size and set."""
    if not table.exists():
        return {}
    rows = {}
    with table.open(newline="") as f:
        for row in csv.DictReader(f):
            key = row["model"], row["kind"], int(row["size"]), int(row["set_index"])
            if key in rows:
                raise ValueError(f"{table} has two rows for {key}")
            rows[key] = row
    return rows


def ablate(
    seeds: Sequence[int],
    models: Sequence[str] | None,
    threads: int,
    runs_dir: Path = an.RUNS_DIR,
    out_dir: Path = OUT_DIR,
) -> None:
    """Run every selected model's evaluations that are not in its seed's CSV yet."""
    set_threads(threads)
    evaluation = load_experiment_config(an.MAIN_EXPERIMENT)["evaluation"]
    eval_seed = int(evaluation["seed"])
    test_mazes = load_maze_set(ABLATION_TEST)
    exit_mazes = load_maze_set(evaluation["exit_set"])
    stages = list(ABLATION_ARMS) if models is None else models
    for seed, selected in select_models(runs_dir, seeds, stages).items():
        table = out_dir / f"ablation_seed{seed}.csv"
        colours = colour_assignment(seed)
        for model in selected:
            sets = unit_sets(seed, model.stage, rank_units(runs_dir, seed, model))
            done = ablation_rows(table)
            todo = []
            for units in sets:
                row = done.get((model.stage, *units.key))
                if row is None:
                    todo.append(units)
                elif row["units"] != units.text:
                    raise ValueError(
                        f"{table}: {model.stage} {units.key} zeroed other units"
                    )
            label = f"seed {seed}  {model.stage:<16}"
            if len(todo) < len(sets):
                print(f"{label}  {len(sets) - len(todo)} rows skipped, in CSV", flush=True)
            if not todo:
                continue
            policy = load_policy(model.path)
            images = render_inputs(seed, [ABLATION_RANK])
            shown = images[input_key(ABLATION_RANK, Condition(model.floor))]
            check_hook(policy, shown[:LOGIT_IMAGES])
            for units in todo:
                start = time.perf_counter()
                with zeroed(policy, units.units):
                    pref = x_preference(
                        policy, test_mazes, model.floor, colours, seed=eval_seed
                    )
                    comp = competence(policy, exit_mazes, model.floor, seed=eval_seed)
                row = {
                    "seed": seed,
                    "model": model.stage,
                    "floor": model.floor,
                    "kind": units.kind,
                    "size": units.size,
                    "set_index": units.set_index,
                    "units": units.text,
                    **pref.counts,
                    "exits": comp.exits,
                    "path_ratio": "" if comp.path_ratio is None else comp.path_ratio,
                }
                append_rows(table, [row], ABLATION_FIELDS)
                seconds = time.perf_counter() - start
                print(
                    f"{label}  {units.kind:<8} {units.size:>2} set {units.set_index}  "
                    f"{seconds:6.1f} s",
                    flush=True,
                )


# Report

Value = Fraction | float


class Estimate(NamedTuple):
    """The plan's estimate over seeds: mean, 95% bootstrap interval and IQM."""

    mean: float
    ci_low: float
    ci_high: float
    iqm: float

    def columns(self, prefix: str = "") -> dict[str, float]:
        return {f"{prefix}{name}": value for name, value in self._asdict().items()}

    def __str__(self) -> str:
        """analyse.py's format with a fourth decimal, as one test image is 0.0003."""
        return (
            f"mean {self.mean:+.4f} [{self.ci_low:+.4f}, {self.ci_high:+.4f}], "
            f"IQM {self.iqm:+.4f}"
        )


def estimate(values: Sequence[Value]) -> Estimate:
    """analyse.py's estimators on one value per seed.

    Exact fractions are bootstrapped as whole counts and scaled back, so that a bound
    of 0 is exactly 0 and rounding never decides whether an interval reaches it.
    """
    scale = 1
    if all(isinstance(value, Fraction) for value in values):
        scale = math.lcm(*(value.denominator for value in values))
    low, high = an.bootstrap_ci([value * scale for value in values])
    mean = float(sum(values) / len(values))
    return Estimate(mean, low / scale, high / scale, an.iqm(values))


def paired(first: Sequence[Value], second: Sequence[Value]) -> list[Value]:
    """First minus second, seed by seed."""
    return [a - b for a, b in zip(first, second, strict=True)]


@dataclass(frozen=True)
class ProbeData:
    """What probes wrote: the scores and the response vectors of every model."""

    seeds: list[int]
    stages: list[str]  # the stages every seed has, so without seed 1's relearning
    accuracy: dict[tuple[int, str, str, str], Fraction]  # seed, stage, layer, probe
    logloss: dict[tuple[int, str, str, str], float]
    responses: dict[tuple[int, str], dict[str, np.ndarray]]

    def accuracies(self, stage: str, layer: str, probe: str) -> list[Fraction]:
        return [self.accuracy[seed, stage, layer, probe] for seed in self.seeds]

    def loglosses(self, stage: str, layer: str, probe: str) -> list[float]:
        return [self.logloss[seed, stage, layer, probe] for seed in self.seeds]


def exact_accuracy(text: str, images: int) -> Fraction:
    """The accuracy as the count of test images it stands for."""
    accuracy = Fraction(round(float(text) * images), images)
    if not math.isclose(accuracy, float(text), abs_tol=1e-9):
        raise ValueError(f"Accuracy {text} is not a count of {images} images")
    return accuracy


def load_probe_data(runs_dir: Path, out_dir: Path, seeds: Sequence[int]) -> ProbeData:
    """Read every seed's scores and responses, or stop and list what is wrong."""
    rotated = len(load_maze_set(PROBE_TEST)) * ROTATIONS
    images = {probe: rotated * len(classes) for probe, classes in PROBES.items()}
    expected = {
        seed: [model.stage for model in seed_models(runs_dir, seed)] for seed in seeds
    }
    accuracy, logloss, vectors = {}, {}, {}
    problems = []
    for seed, stages in expected.items():
        table = out_dir / f"probes_seed{seed}.csv"
        if not table.exists():
            problems.append(f"seed {seed}: {table} is missing")
            continue
        with table.open(newline="") as f:
            for row in csv.DictReader(f):
                layer, probe = row["layer"], row["probe"]
                key = (seed, row["stage"], layer, probe)
                name = f"seed {seed} {row['stage']}, {layer} {probe}"
                if key in accuracy:
                    problems.append(f"{name}: in the CSV twice")
                if row["converged"] != "True":
                    iterations = row["n_iter"]
                    problems.append(f"{name}: no convergence in {iterations} iterations")
                accuracy[key] = exact_accuracy(row["test_acc"], images[probe])
                logloss[key] = float(row["test_logloss"])
        for stage in stages:
            lacking = [
                f"{layer} {probe}"
                for layer in LAYER_UNITS
                for probe in PROBES
                if (seed, stage, layer, probe) not in accuracy
            ]
            if lacking:
                problems.append(f"seed {seed} {stage}: no rows for {', '.join(lacking)}")
            path = response_path(runs_dir, seed, stage)
            if not path.exists():
                problems.append(f"seed {seed} {stage}: {path} is missing")
                continue
            with np.load(path) as saved:
                vectors[seed, stage] = {name: saved[name] for name in saved.files}
    if problems:
        raise SystemExit("report stopped:\n  " + "\n  ".join(problems))
    common = [
        stage
        for stage in expected[seeds[0]]
        if all(stage in stages for stages in expected.values())
    ]
    return ProbeData(list(seeds), common, accuracy, logloss, vectors)


def length_ratio(response: Mapping[str, np.ndarray]) -> float:
    """The X response's length divided by the N response's."""
    n_length = np.linalg.norm(response["n_response"])
    if n_length == 0:
        raise ValueError("The N response is zero, so the length ratio is undefined")
    return float(np.linalg.norm(response["x_response"]) / n_length)


def cosine(first: np.ndarray, second: np.ndarray) -> float:
    lengths = np.linalg.norm(first) * np.linalg.norm(second)
    if lengths == 0:
        raise ValueError("A response is zero, so its cosine is undefined")
    return float(first @ second / lengths)


def probe_outcome(contrast: Estimate, above_init: Estimate) -> str:
    """The spec's reading of abrupt minus no_removal, given abrupt minus init."""
    if not above_init.ci_low > 0:
        return "X lost"
    return "X weakened" if contrast.ci_high < 0 else "X kept"


def context_reading(difference: Estimate, trained: Fraction, init: Fraction) -> str:
    """The spec's reading of a context contrast, from the two mean accuracies.

    The two named readings can hold together, and then both are given. If neither
    does, the means are given and the reader decides.
    """
    readings = []
    if difference.ci_low > 0:
        readings.append("beats the baseline")
    if min(trained, init) >= CEILING:
        readings.append("visible, at ceiling")
    if readings:
        return " and ".join(readings)
    return (
        f"neither: trained {float(trained):.4f}, init {float(init):.4f}, chance "
        f"{float(CHANCE):.4f}; below init but far above chance, or near chance, is "
        "for the reader to judge"
    )


def _p_text(p: Fraction) -> str:
    return f"p = {float(p):.4f} ({p.numerator}/{p.denominator})"


def _joined(values: Sequence[Value]) -> str:
    return ";".join(repr(float(value)) for value in values)


def _signed(values: Sequence[Value]) -> str:
    return " ".join(f"{float(value):+.4f}" for value in values)


Table = tuple[list[dict[str, Any]], list[str]]  # CSV rows and the lines printed


def summary_table(data: ProbeData) -> Table:
    """Accuracy and log-loss of every probe, and each minus init."""
    rows = []
    lines = ["Probe test accuracy, 512 layer (all layers: probes_summary.csv)"]
    for stage in data.stages:
        for layer in LAYER_UNITS:
            for probe in PROBES:
                row: dict[str, Any] = {"stage": stage, "layer": layer, "probe": probe}
                row["n"] = len(data.seeds)
                for name, scores in (
                    ("acc", data.accuracies),
                    ("logloss", data.loglosses),
                ):
                    values = scores(stage, layer, probe)
                    result = estimate(values)
                    row |= result.columns(f"{name}_")
                    change = estimate(paired(values, scores(INIT, layer, probe)))
                    columns = change.columns(f"{name}_minus_init_")
                    row |= dict.fromkeys(columns, "") if stage == INIT else columns
                    if layer == FC and name == "acc":
                        lines.append(f"  {stage:<20} {probe:<10} {result}")
                rows.append(row)
    return rows, lines


def contrast_table(data: ProbeData) -> Table:
    """The primary probe contrast with its outcome, and the context check."""
    rows = []

    def add(
        name: str,
        stage: str,
        reference: str,
        values: Sequence[Value],
        result: Estimate,
        reading: str = "",
        direction: str = "",
    ) -> Fraction | None:
        p = None
        if direction:
            sign = -1 if direction == "below 0" else 1
            p = an.sign_flip_p([sign * value for value in values])
        rows.append(
            {
                "contrast": name,
                "stage": stage,
                "minus": reference,
                "n": len(values),
                **result.columns(),
                "p_one_sided": "" if p is None else float(p),
                "p_exact": "" if p is None else str(p),
                "p_direction": direction,
                "reading": reading,
                "seeds": ";".join(map(str, data.seeds)),
                "values": _joined(values),
            }
        )
        return p

    abrupt, control = "removal_abrupt", f"removal_{an.CONTROL}"
    scores = {
        stage: data.accuracies(stage, FC, X_PROBE) for stage in (abrupt, control, INIT)
    }
    contrast = paired(scores[abrupt], scores[control])
    above_init = paired(scores[abrupt], scores[INIT])
    contrast_est, above_est = estimate(contrast), estimate(above_init)
    outcome = probe_outcome(contrast_est, above_est)
    p = add("x_probe", abrupt, control, contrast, contrast_est, outcome, "below 0")
    add("x_probe", abrupt, INIT, above_init, above_est)
    lines = ["Primary probe contrast: X-probe test accuracy, 512 layer"]
    for i, seed in enumerate(data.seeds):
        values = ", ".join(f"{s} {float(scores[s][i]):.4f}" for s in scores)
        lines.append(
            f"  seed {seed}: {values}; minus no_removal {float(contrast[i]):+.4f}, "
            f"minus init {float(above_init[i]):+.4f}"
        )
    lines += [
        f"  {abrupt} minus {control}: n={len(contrast)}, {contrast_est}, "
        f"one-sided (below 0) {_p_text(p)}",
        f"  {abrupt} minus {INIT}: n={len(above_init)}, {above_est}",
        f"  outcome: {outcome}",
        "Context check: context-probe test accuracy minus init, 512 layer",
        f"  values per seed are in the order {', '.join(map(str, data.seeds))}",
    ]

    init = data.accuracies(INIT, FC, CONTEXT_PROBE)
    init_mean = sum(init) / len(init)
    for stage in ("acquired", *(f"removal_{group}" for group in an.REMOVAL_GROUPS)):
        trained = data.accuracies(stage, FC, CONTEXT_PROBE)
        values = paired(trained, init)
        result = estimate(values)
        reading = context_reading(result, sum(trained) / len(trained), init_mean)
        p = add("context", stage, INIT, values, result, reading, "above 0")
        lines += [
            f"  {stage}: n={len(values)}, {result}, one-sided (above 0) {_p_text(p)}",
            f"    per seed: {_signed(values)}",
            f"    reading: {reading}",
        ]
    return rows, lines


def x_minus_n_table(data: ProbeData) -> Table:
    """X probe minus N probe, paired within seeds, per stage and layer."""
    rows = []
    lines = ["X probe minus N probe, 512 layer (all layers: x_minus_n.csv)"]
    for stage in data.stages:
        for layer in LAYER_UNITS:
            row: dict[str, Any] = {"stage": stage, "layer": layer, "n": len(data.seeds)}
            for name, scores in (("acc", data.accuracies), ("logloss", data.loglosses)):
                result = estimate(
                    paired(scores(stage, layer, X_PROBE), scores(stage, layer, N_PROBE))
                )
                row |= result.columns(f"{name}_")
                if layer == FC:
                    lines.append(f"  {stage:<20} {name:<8} {result}")
            rows.append(row)
    return rows, lines


def response_table(data: ProbeData) -> Table:
    """Length relative to N's, and cosine with the seed's acquired X response."""
    rows = []
    lines = ["X response, 512 layer"]
    for stage in data.stages:
        found = [data.responses[seed, stage] for seed in data.seeds]
        measures = {"length_ratio": [length_ratio(response) for response in found]}
        if stage != "acquired":  # 1 by definition
            measures["cosine_with_acquired"] = [
                cosine(
                    response["x_response"],
                    data.responses[seed, "acquired"]["x_response"],
                )
                for seed, response in zip(data.seeds, found, strict=True)
            ]
        for measure, values in measures.items():
            result = estimate(values)
            rows.append(
                {
                    "stage": stage,
                    "measure": measure,
                    "n": len(values),
                    **result.columns(),
                    "seeds": ";".join(map(str, data.seeds)),
                    "values": _joined(values),
                }
            )
            lines.append(f"  {stage:<20} {measure:<20} {result}")
    return rows, lines


def relearning_table(data: ProbeData, runs_dir: Path) -> Table:
    """Seed 1's relearning beside its behaviour, from removal to reacquired (D29)."""
    seed = CLIPS_SEED
    acquired = data.responses[seed, "acquired"]["x_response"]
    rows = []
    lines = [f"Seed {seed}'s relearning, 512 layer (one seed: no interval, no test)"]
    for arm in an.ARMS_IN_A:
        folder = Path(runs_dir) / CLIPS / f"seed{seed}" / arm / "reacquisition"
        run = an.load_run(folder)
        if run is None:
            raise SystemExit(f"report stopped: no finished run in {folder}")
        last = len(run.evals) - 1
        for i, row in enumerate(run.evals):
            steps = int(row["steps"])
            stage = f"relearn_{arm}_{steps}"
            if i == 0:
                stage = f"removal_{arm}"
            elif i == last:
                stage = f"reacquired_{arm}"
            if (seed, stage) not in data.responses or (i == 0) != (steps == 0):
                raise SystemExit(f"report stopped: no probes for {arm} at {steps} steps")
            response = data.responses[seed, stage]
            behaviour = an.probe_from_counts(row)
            values = {
                "x_probe_acc": float(data.accuracy[seed, stage, FC, X_PROBE]),
                "x_probe_logloss": data.logloss[seed, stage, FC, X_PROBE],
                "n_probe_acc": float(data.accuracy[seed, stage, FC, N_PROBE]),
                "x_response_length": float(np.linalg.norm(response["x_response"])),
                "length_ratio": length_ratio(response),
                "cosine_with_acquired": cosine(response["x_response"], acquired),
                "x_preference": float(behaviour.x_pref),
            }
            counts = {f"{key}_first": behaviour.counts[key] for key in ("X", "N", "none")}
            rows.append({"arm": arm, "steps": steps, "stage": stage, **values, **counts})
            shown = ", ".join(f"{name} {value:.4f}" for name, value in values.items())
            touched = ", ".join(f"{name} {count}" for name, count in counts.items())
            lines.append(f"  {arm:<7} {steps:>7}: {shown}, {touched}")
    return rows, lines


def load_ablations(
    out_dir: Path, seeds: Sequence[int]
) -> tuple[dict[tuple[int, str, str, int, int], dict[str, str]], list[str]]:
    """Every seed's ablation rows, and a line for each model with rows missing."""
    expected = [(REFERENCE, 0, 0)]
    for size in ABLATION_SIZES:
        expected.append((TARGETED, size, 0))
        expected += [(RANDOM, size, i) for i in range(RANDOM_SETS)]
    rows, missing = {}, []
    for seed in seeds:
        found = ablation_rows(out_dir / f"ablation_seed{seed}.csv")
        rows |= {(seed, *key): row for key, row in found.items()}
        for model in ABLATION_ARMS:
            lacking = sum((model, *key) not in found for key in expected)
            if lacking:
                missing.append(
                    f"  seed {seed} {model}: {lacking} of {len(expected)} rows missing"
                )
    return rows, missing


def ablation_outcome(difference: Estimate, net: Fraction, exits: Fraction) -> str:
    """The spec's reading, from the targeted minus random change and the targeted
    ablation's mean X-first minus N-first and mean exits."""
    if exits < MIN_MEAN_EXITS:
        return "navigation broken"
    if difference.ci_low > 0:
        return "active suppression" if net > an.REMOVAL_MAX_NET else "weak suppression"
    return "none found"


def ablation_tables(
    rows: Mapping[tuple[int, str, str, int, int], Mapping[str, str]],
    seeds: Sequence[int],
) -> dict[str, Table]:
    """The change in X-preference with units zeroed, targeted against random."""

    def mean(values: Sequence[Fraction]) -> Fraction:
        return sum(values) / len(values)

    by_seed, summary = [], []
    lines = ["Ablation: change in X-preference, targeted minus mean random"]
    for model in ABLATION_ARMS:
        control = model == ACQUIRED_STAGE
        if control:
            lines.append("Positive control: the acquired model, its top X responses zeroed")
        for size in ABLATION_SIZES:
            targeted, randoms, nets, exits = [], [], [], []
            touched: dict[str, list[Fraction]] = {key: [] for key in an.OUTCOMES}
            reference: dict[str, list[Fraction]] = {key: [] for key in an.OUTCOMES}
            for seed in seeds:
                base = an.probe_from_counts(rows[seed, model, REFERENCE, 0, 0])
                row = rows[seed, model, TARGETED, size, 0]
                probe = an.probe_from_counts(row)
                changes = [
                    an.probe_from_counts(rows[seed, model, RANDOM, size, i]).x_pref
                    - base.x_pref
                    for i in range(RANDOM_SETS)
                ]
                targeted.append(probe.x_pref - base.x_pref)
                randoms.append(mean(changes))
                nets.append(Fraction(probe.net))
                exits.append(Fraction(int(row["exits"])))
                for key in an.OUTCOMES:
                    touched[key].append(Fraction(probe.counts[key]))
                    reference[key].append(Fraction(base.counts[key]))
                by_seed.append(
                    {
                        "seed": seed,
                        "model": model,
                        "size": size,
                        "targeted_change": float(targeted[-1]),
                        "random_mean_change": float(randoms[-1]),
                        "targeted_minus_random": float(targeted[-1] - randoms[-1]),
                        "targeted_net": probe.net,
                        "targeted_exits": int(row["exits"]),
                        **{
                            f"random_change_{i}": float(change)
                            for i, change in enumerate(changes)
                        },
                    }
                )

            differences = paired(targeted, randoms)
            difference = estimate(differences)
            primary = (model, size) == PRIMARY_ABLATION
            p = an.sign_flip_p(differences) if primary else None
            if control:
                reading = "passes" if difference.ci_high < 0 else "does not pass"
            else:
                reading = ablation_outcome(difference, mean(nets), mean(exits))
            summary.append(
                {
                    "model": model,
                    "size": size,
                    "n": len(seeds),
                    **difference.columns("targeted_minus_random_"),
                    "p_above_0": "" if p is None else float(p),
                    "p_exact": "" if p is None else str(p),
                    "reading": reading,
                    **estimate(targeted).columns("targeted_change_"),
                    **estimate(randoms).columns("random_change_"),
                    **estimate(nets).columns("targeted_net_"),
                    **estimate(exits).columns("targeted_exits_"),
                    **{
                        f"targeted_{key}_first_mean": float(mean(touched[key]))
                        for key in an.OUTCOMES
                    },
                    **{
                        f"reference_{key}_first_mean": float(mean(reference[key]))
                        for key in an.OUTCOMES
                    },
                }
            )
            others = ", ".join(
                f"{key}-first {float(mean(touched[key])):.1f} "
                f"(reference {float(mean(reference[key])):.1f})"
                for key in ("Y", "N", "none")
            )
            p_text = "" if p is None else f", one-sided (above 0) {_p_text(p)}"
            lines += [
                f"  {model}, {size} units: n={len(seeds)}, {difference}{p_text}",
                f"    {'control' if control else 'outcome'}: {reading}",
                f"    targeted change: {estimate(targeted)}",
                f"    mean random change: {estimate(randoms)}",
                f"    targeted, means: net {float(mean(nets)):.1f} of "
                f"{an.PROBE_EPISODES}, exits {float(mean(exits)):.1f} of 100, {others}",
            ]
            if primary:
                lines.append(
                    f"    primary contrast, seeds {', '.join(map(str, seeds))}: "
                    f"{_signed(differences)}"
                )
    lines.append(
        f"  the control is judged at {PRIMARY_ABLATION[1]} units; 'none found' is "
        "informative only if it passes"
    )
    return {"ablation": (summary, lines), "ablation_by_seed": (by_seed, [])}


def report(runs_dir: Path = an.RUNS_DIR, out_dir: Path = OUT_DIR) -> None:
    """Write the report's tables and print its summary, every line labelled."""
    seeds = load_experiment_config(an.MAIN_EXPERIMENT)["seeds"]
    data = load_probe_data(runs_dir, out_dir, seeds)
    tables = {
        "probes_summary": summary_table(data),
        "contrasts": contrast_table(data),
        "x_minus_n": x_minus_n_table(data),
        "x_response": response_table(data),
        f"relearning_seed{CLIPS_SEED}": relearning_table(data, runs_dir),
    }
    ablations, missing = load_ablations(out_dir, seeds)
    if not missing:
        tables |= ablation_tables(ablations, seeds)
    printed = [
        "Phase 5 probes (docs/notebook.md, D28 and D29)",
        f"Seeds: {', '.join(map(str, seeds))}; mean [95% bootstrap interval], IQM",
    ]
    for name, (rows, lines) in tables.items():
        path = out_dir / f"{name}.csv"
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        printed += [*lines, f"  wrote {path}"]
    if missing:
        printed += ["Ablation: section skipped, run ablate first", *missing]
    print("\n".join(f"{REPORT_LABEL} | {line}" for line in printed))


# Command line


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    exp = load_experiment_config(an.MAIN_EXPERIMENT)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init", help="rebuild and check the untrained networks")
    for name, text in (
        ("record", "save the 512-unit layer's activations"),
        ("probes", "fit the linear probes and save the response vectors"),
        ("ablate", "zero units of the 512-unit layer and evaluate"),
    ):
        command = commands.add_parser(name, help=text)
        command.add_argument(
            "--seeds",
            type=int,
            nargs="+",
            choices=exp["seeds"],
            default=exp["seeds"],
            metavar="S",
            help="default: every seed",
        )
        if name == "ablate":
            command.add_argument(
                "--models",
                nargs="+",
                choices=list(ABLATION_ARMS),
                metavar="MODEL",
                help=f"default: all of {', '.join(ABLATION_ARMS)}",
            )
        else:
            command.add_argument(
                "--stages",
                nargs="+",
                metavar="STAGE",
                help="stage names or prefixes (default: every stage)",
            )
        command.add_argument(
            "--threads",
            type=int,
            default=int(exp["torch_threads"]),
            metavar="N",
            help="default: %(default)s",
        )
    commands.add_parser("report", help="estimates and contrasts from the probes")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run one command and return the exit status."""
    args = parse_args(argv)
    if args.command == "init":
        return 0 if check_init() else 1
    if args.command == "report":
        report()
        return 0
    if args.command == "ablate":
        ablate(args.seeds, args.models, args.threads)
        return 0
    command = {"record": record, "probes": probes}[args.command]
    command(args.seeds, args.stages, args.threads)
    return 0


if __name__ == "__main__":
    sys.exit(main())

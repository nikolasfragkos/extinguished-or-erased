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

--stages takes stage names or prefixes. A full name selects that stage alone, so
removal_abrupt leaves out removal_abrupt_b. Several processes may share a seed if their
stages differ. The stages: init, acquired, removal_<group>, resurgence_10240,
resurgence_100352, reacquired_<arm>, xnaive and, for seed 1 only, relearn_<arm>_<steps>.

Usage:
    env -u PYTHONPATH .venv/bin/python scripts/mechanism.py init
    env -u PYTHONPATH .venv/bin/python scripts/mechanism.py record \\
        [--seeds S ...] [--stages STAGE ...] [--threads N]
    env -u PYTHONPATH .venv/bin/python scripts/mechanism.py probes \\
        [--seeds S ...] [--stages STAGE ...] [--threads N]
"""

import argparse
import csv
import fcntl
import os
import sys
import time
import warnings
from collections.abc import Mapping, Sequence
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
RELEARN_MODELS = 24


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
    """Seed 1's reacquisition checkpoints between step 0 and the last one (D29)."""
    models = []
    for arm in an.ARMS_IN_A:
        run = Path(runs_dir) / CLIPS / f"seed{CLIPS_SEED}" / arm / "reacquisition"
        steps = sorted(int(path.name) for path in (run / CHECKPOINT_DIR).iterdir())
        if steps[0] != 0:
            raise ValueError(f"{run} has no checkpoint at step 0")
        for step in steps[1:-1]:
            path = run / CHECKPOINT_DIR / f"{step:09d}" / MODEL_FILE
            stage = f"relearn_{arm}_{step}"
            models.append(StageModel(stage, path, an.ACQUISITION_FLOOR))
    if len(models) != RELEARN_MODELS:
        raise ValueError(f"{len(models)} relearning models, not {RELEARN_MODELS}")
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


def append_rows(table: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Append one model's rows under a lock, as other processes may share the file."""
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("a", newline="") as f:
        fcntl.flock(f, fcntl.LOCK_EX)  # released when the file closes
        writer = csv.DictWriter(f, PROBE_FIELDS)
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


# Command line


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    exp = load_experiment_config(an.MAIN_EXPERIMENT)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init", help="rebuild and check the untrained networks")
    for name, text in (
        ("record", "save the 512-unit layer's activations"),
        ("probes", "fit the linear probes and save the response vectors"),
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
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run one command and return the exit status."""
    args = parse_args(argv)
    if args.command == "init":
        return 0 if check_init() else 1
    command = {"record": record, "probes": probes}[args.command]
    command(args.seeds, args.stages, args.threads)
    return 0


if __name__ == "__main__":
    sys.exit(main())

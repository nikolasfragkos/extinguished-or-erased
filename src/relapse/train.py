"""Train one phase of one group for one seed (docs/design.md, "Phases and stopping").

A new phase either starts a new agent (acquisition) or continues a trained one with
--init, keeping its weights and optimiser state and restarting the step count. --resume
continues an interrupted phase from its latest checkpoint, counters included.

Usage:
    python -m relapse.train --experiment configs/experiments/pilot.yaml --seed 0 \\
        --group main --phase acquisition
    python -m relapse.train --experiment configs/experiments/pilot.yaml --seed 0 \\
        --group abrupt --phase removal \\
        --init runs/pilot/seed0/main/acquisition/model.zip
"""

import argparse
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

os.environ["SDL_VIDEODRIVER"] = "dummy"

import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from relapse.callbacks import (
    EVAL_FIELDS,
    EVAL_FILE,
    KEEP_CHECKPOINTS,
    METADATA_FILE,
    MODEL_FILE,
    REWARD_STATE_FILE,
    ROLLOUT_FILE,
    STOP_RULES,
    Criterion,
    CsvLog,
    EvalSettings,
    PhaseCallback,
    PhaseSettings,
    file_sha256,
    git_state,
    read_json,
    rollout_fields,
)
from relapse.env import colour_assignment, load_env_config
from relapse.evaluate import load_maze_set
from relapse.rewards import build_vec_env, load_reward_config, phase_spec
from relapse.seeding import derive_seed

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"
ENV_CONFIG = CONFIG_DIR / "env.yaml"
PPO_CONFIG = CONFIG_DIR / "ppo.yaml"
REWARD_CONFIG = CONFIG_DIR / "rewards.yaml"
RUNS_DIR = REPO_ROOT / "runs"
TB_DIR = "tb"
VEC_CLASSES = {"dummy": DummyVecEnv, "subproc": SubprocVecEnv}
PPO_CONFIG_KEYS = ("policy", "n_envs", "device", "kwargs")
EXPERIMENT_KEYS = (
    "seeds",
    "vec_env",
    "torch_threads",
    "evaluation",
    "criterion",
    "phases",
)
PHASE_KEYS = ("stop", "eval_every", "keep_checkpoints")
LIMIT_KEY = {"criterion": "cap", "budget": "budget"}


def load_ppo_config(path: Path = PPO_CONFIG) -> dict[str, Any]:
    """Read the PPO configuration and check that every key is present."""
    with Path(path).open() as f:
        ppo_cfg = yaml.safe_load(f)
    missing = [key for key in PPO_CONFIG_KEYS if key not in ppo_cfg]
    if missing:
        raise ValueError(f"{path} is missing keys {missing}")
    return ppo_cfg


def load_experiment_config(path: Path) -> dict[str, Any]:
    """Read an experiment configuration and check its keys and every phase entry."""
    with Path(path).open() as f:
        exp = yaml.safe_load(f)
    missing = [key for key in EXPERIMENT_KEYS if key not in exp]
    if missing:
        raise ValueError(f"{path} is missing keys {missing}")
    if "n_envs" in exp:
        raise ValueError(f"{path}: n_envs belongs in configs/ppo.yaml, not here")
    if exp["vec_env"] not in VEC_CLASSES:
        raise ValueError(f"{path}: vec_env must be one of {list(VEC_CLASSES)}")
    for phase in exp["phases"]:
        phase_settings(exp, phase)
    return exp


def phase_settings(exp: Mapping[str, Any], phase: str) -> PhaseSettings:
    """The stop rule, limit, evaluation interval and checkpoint policy of a phase."""
    if phase not in exp["phases"]:
        raise ValueError(
            f"No phase {phase!r} in the experiment; it has {list(exp['phases'])}"
        )
    entry = exp["phases"][phase]
    missing = [key for key in PHASE_KEYS if key not in entry]
    if missing:
        raise ValueError(f"Phase {phase!r} is missing keys {missing}")
    stop = entry["stop"]
    if stop not in STOP_RULES:
        raise ValueError(f"Phase {phase!r}: stop must be one of {STOP_RULES}")
    if entry["keep_checkpoints"] not in KEEP_CHECKPOINTS:
        raise ValueError(
            f"Phase {phase!r}: keep_checkpoints must be one of {KEEP_CHECKPOINTS}"
        )
    limit_key = LIMIT_KEY[stop]
    if limit_key not in entry:
        raise ValueError(f"Phase {phase!r} stops by {stop} and needs {limit_key!r}")
    settings = PhaseSettings(
        stop=stop,
        limit=int(entry[limit_key]),
        eval_every=int(entry["eval_every"]),
        keep_checkpoints=entry["keep_checkpoints"],
    )
    if settings.limit <= 0 or settings.eval_every <= 0:
        raise ValueError(f"Phase {phase!r}: {limit_key} and eval_every must be > 0")
    return settings


def phase_dir(
    runs_dir: Path, experiment: Path, seed: int, group: str, phase: str
) -> Path:
    """runs/<experiment>/seed<seed>/<group>/<phase>/"""
    return Path(runs_dir) / Path(experiment).stem / f"seed{seed}" / group / phase


def config_hashes(experiment: Path) -> dict[str, str]:
    """SHA-256 of every configuration file the run reads."""
    hashes = {}
    for path in (ENV_CONFIG, PPO_CONFIG, REWARD_CONFIG, Path(experiment).resolve()):
        try:
            name = str(path.relative_to(REPO_ROOT))
        except ValueError:
            name = str(path)
        hashes[name] = file_sha256(path)
    return hashes


def eval_colours(
    colours: Mapping[str, str], roles: tuple[str, ...]
) -> tuple[dict[str, str], str]:
    """Probe colours and target: with M present, the probe's target cell is magenta."""
    if "M" in roles:
        return {**colours, "X": colours["M"]}, "M"
    return dict(colours), "X"


def run_phase(
    experiment: Path,
    seed: int,
    group: str,
    phase: str,
    init: Path | None = None,
    resume: bool = False,
    runs_dir: Path = RUNS_DIR,
) -> dict[str, Any]:
    """Train one phase to its criterion, cap or budget and return its metadata."""
    exp = load_experiment_config(experiment)
    if seed not in exp["seeds"]:
        raise ValueError(f"Seed {seed} is not in the experiment's seeds {exp['seeds']}")
    if init is not None and resume:
        raise ValueError("--resume continues from the phase's checkpoint; drop --init")
    settings = phase_settings(exp, phase)
    env_cfg = load_env_config(ENV_CONFIG)
    ppo_cfg = load_ppo_config(PPO_CONFIG)
    reward_cfg = load_reward_config(REWARD_CONFIG)
    spec = phase_spec(reward_cfg, group, phase)

    out_dir = phase_dir(runs_dir, experiment, seed, group, phase)
    metadata_path = out_dir / METADATA_FILE
    if resume:
        if not metadata_path.exists():
            raise FileNotFoundError(f"No checkpoint to resume in {out_dir}")
        saved = read_json(metadata_path)
        if saved["status"] == "finished":
            raise ValueError(f"{group}/{phase} for seed {seed} has already finished")
        steps = int(saved["steps"])
    else:
        if out_dir.exists() and any(out_dir.iterdir()):
            raise FileExistsError(f"{out_dir} is not empty; pass --resume to continue")
        out_dir.mkdir(parents=True, exist_ok=True)
        saved, steps = None, 0

    torch.set_num_threads(int(exp["torch_threads"]))
    train_seed = derive_seed(seed, group, phase)
    session_seed = train_seed
    if resume:
        session_seed = derive_seed(seed, group, phase, "resume", steps)
    colours = colour_assignment(seed)
    vec_env = build_vec_env(
        env_cfg,
        reward_cfg,
        group,
        phase,
        session_seed,
        int(ppo_cfg["n_envs"]),
        VEC_CLASSES[exp["vec_env"]],
        colours,
    )
    reward_env = vec_env.venv
    try:
        if resume:
            model = PPO.load(
                out_dir / MODEL_FILE, env=vec_env, device=ppo_cfg["device"]
            )
            if model.num_timesteps != steps:
                raise ValueError(
                    f"{MODEL_FILE} is at {model.num_timesteps} steps but "
                    f"{METADATA_FILE} at {steps}; the checkpoint is incomplete"
                )
            model.set_random_seed(session_seed)
            model._last_obs = None  # the environments are new, so start new episodes
            reward_env.load_state_dict(read_json(out_dir / REWARD_STATE_FILE))
            CsvLog(out_dir / ROLLOUT_FILE, rollout_fields(spec.roles)).keep_until(steps)
            CsvLog(out_dir / EVAL_FILE, EVAL_FIELDS).keep_until(steps)
        elif init is not None:
            model = PPO.load(init, env=vec_env, device=ppo_cfg["device"])
            model.set_random_seed(train_seed)
        else:
            model = PPO(
                ppo_cfg["policy"],
                vec_env,
                device=ppo_cfg["device"],
                seed=train_seed,
                verbose=0,
                **ppo_cfg["kwargs"],
            )
        model.set_logger(configure(str(out_dir / TB_DIR), ["tensorboard"]))

        probe_colours, target = eval_colours(colours, spec.roles)
        evaluation = EvalSettings(
            seed=int(exp["evaluation"]["seed"]),
            probe_mazes=load_maze_set(exp["evaluation"]["probe_set"]),
            exit_mazes=load_maze_set(exp["evaluation"]["exit_set"]),
            floor=spec.floor,
            colours=probe_colours,
            target=target,
        )
        git = git_state(REPO_ROOT)
        sessions = list(saved["sessions"]) if saved else []
        sessions.append({**git, "start_steps": steps, "seed": session_seed})
        metadata = {
            "experiment": Path(experiment).stem,
            "seed": seed,
            "group": group,
            "phase": phase,
            "floor": spec.floor,
            "roles": list(spec.roles),
            "colours": colours,
            "train_seed": train_seed,
            "git": git,
            "sessions": sessions,
            "config_sha256": config_hashes(experiment),
            "init": saved["init"] if saved else _init_record(init),
            "settings": {
                "stop": settings.stop,
                "limit": settings.limit,
                "eval_every": settings.eval_every,
                "keep_checkpoints": settings.keep_checkpoints,
                "criterion": dict(exp["criterion"]),
                "evaluation": dict(exp["evaluation"]),
                "n_envs": int(ppo_cfg["n_envs"]),
                "vec_env": exp["vec_env"],
                "torch_threads": int(exp["torch_threads"]),
            },
        }
        callback = PhaseCallback(
            out_dir,
            settings,
            Criterion(**{k: float(v) for k, v in exp["criterion"].items()}),
            evaluation,
            reward_env,
            metadata,
            progress=saved["progress"] if saved else None,
        )
        model.learn(
            total_timesteps=settings.limit - steps,
            callback=callback,
            log_interval=None,
            reset_num_timesteps=not resume,
        )
    finally:
        vec_env.close()
    return read_json(metadata_path)


def _init_record(init: Path | None) -> dict[str, str] | None:
    if init is None:
        return None
    return {"path": str(init), "sha256": file_sha256(init)}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True, help="the agent's seed")
    parser.add_argument("--group", required=True)
    parser.add_argument("--phase", required=True)
    parser.add_argument(
        "--init", type=Path, help="model.zip of the trained agent this phase continues"
    )
    parser.add_argument(
        "--resume", action="store_true", help="continue this phase from its checkpoint"
    )
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Run one phase and print where it stopped."""
    args = parse_args(argv)
    metadata = run_phase(
        args.experiment,
        args.seed,
        args.group,
        args.phase,
        init=args.init,
        resume=args.resume,
        runs_dir=args.runs_dir,
    )
    keys = ("group", "phase", "seed", "steps", "stop_reason", "steps_to_criterion")
    print(json.dumps({key: metadata[key] for key in keys}, indent=2))


if __name__ == "__main__":
    main()

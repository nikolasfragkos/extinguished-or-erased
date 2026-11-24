"""The phase callback: rollout logs, evaluations, stopping and checkpoints.

``PhaseCallback`` runs inside ``PPO.learn``. SB3 calls ``_on_rollout_start`` after the
previous rollout's update, so the model it sees has learned from every rollout so far;
that is where the previous rollout's log row is written and where evaluations,
checkpoints and the stopping decision happen. A stop takes effect at the next
environment step, before any further update, so the saved model is the evaluated one.
"""

import csv
import hashlib
import json
import os
import shutil
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from relapse.env import EXIT_ROLE
from relapse.evaluate import competence, x_preference
from relapse.layouts import Layout
from relapse.rewards import RewardVecWrapper

STOP_RULES = ("criterion", "budget")
KEEP_CHECKPOINTS = ("latest_and_final", "all")
MODEL_FILE = "model.zip"
REWARD_STATE_FILE = "reward_state.json"
METADATA_FILE = "metadata.json"
ROLLOUT_FILE = "rollout.csv"
EVAL_FILE = "eval.csv"
CHECKPOINT_DIR = "checkpoints"
NOT_REACHED = "not reached"
EVAL_FIELDS = (
    "steps",
    "floor",
    "target",
    "X",
    "Y",
    "N",
    "none",
    "p_x",
    "p_y",
    "p_n",
    "p_none",
    "x_preference",
    "exits",
    "exit_rate",
    "path_ratio",
    "criterion_met",
    "wall_clock_s",
    "eval_s",
)


@dataclass(frozen=True)
class PhaseSettings:
    """One phase's entry in the experiment configuration."""

    stop: str
    limit: int  # the cap of a criterion phase, or the budget of a budget phase
    eval_every: int
    keep_checkpoints: str


@dataclass(frozen=True)
class Criterion:
    """Thresholds that end a criterion phase; both must hold at one evaluation."""

    x_preference: float
    exit_rate: float

    def met(self, x_net: int, episodes: int, exits: int, exit_episodes: int) -> bool:
        """Compare counts as exact fractions, so 240 of 300 net meets 0.8.

        x_net is X-first minus N-first over the probe episodes. The thresholds go
        through their decimal strings, so 0.8 is exactly 4/5.
        """
        x_pref_ok = Fraction(x_net, episodes) >= Fraction(str(self.x_preference))
        exits_ok = Fraction(exits, exit_episodes) >= Fraction(str(self.exit_rate))
        return x_pref_ok and exits_ok


@dataclass(frozen=True)
class EvalSettings:
    """What every evaluation of a phase plays."""

    seed: int
    probe_mazes: Sequence[Layout]
    exit_mazes: Sequence[Layout]
    floor: str
    colours: Mapping[str, str]  # X's entry is the colour the probe's target is drawn in
    target: str  # X, or M for the X-naive acquisition


def git_state(repo_root: Path) -> dict[str, Any]:
    """The commit hash and whether the working tree differs from it."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(repo_root), *args],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    try:
        commit = git("rev-parse", "HEAD")
        return {"commit": commit, "dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path: Path, data: Mapping[str, Any]) -> None:
    """Write through a temporary file and a rename, so a crash leaves no half file."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(tmp, path)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


class CsvLog:
    """A CSV file with a fixed header, appended to row by row."""

    def __init__(self, path: Path, fields: Sequence[str]) -> None:
        self.path = Path(path)
        self.fields = tuple(fields)
        if not self.path.exists():
            with self.path.open("w", newline="") as f:
                csv.writer(f).writerow(self.fields)

    def write(self, row: Mapping[str, Any]) -> None:
        with self.path.open("a", newline="") as f:
            csv.DictWriter(f, self.fields).writerow(row)

    def keep_until(self, steps: int) -> None:
        """Drop rows logged after ``steps``, the step of the checkpoint resumed from."""
        with self.path.open(newline="") as f:
            rows = [row for row in csv.DictReader(f) if int(row["steps"]) <= steps]
        tmp = self.path.with_name(self.path.name + ".tmp")
        with tmp.open("w", newline="") as f:
            writer = csv.DictWriter(f, self.fields)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp, self.path)


def object_roles(roles: Sequence[str]) -> tuple[str, ...]:
    """The roles logged per episode; E is left out, as its contacts are the exits."""
    return tuple(role for role in roles if role != EXIT_ROLE)


def rollout_fields(roles: Sequence[str]) -> tuple[str, ...]:
    per_role = [f"contacts_{role}" for role in object_roles(roles)]
    per_role += [f"rewarded_{role}" for role in object_roles(roles)]
    return (
        "steps",
        "episodes",
        "ep_return_mean",
        "ep_length_mean",
        "exit_rate",
        *per_role,
        "entropy",
        "approx_kl",
        "value_loss",
        "steps_per_s",
    )


class PhaseCallback(BaseCallback):
    """Logs every rollout, evaluates, stops the phase and writes checkpoints.

    ``metadata`` holds the fixed fields of metadata.json (seeds, group, phase, commit,
    config hashes); ``progress`` is the state a resumed phase continues from, None for a
    new phase.
    """

    def __init__(
        self,
        out_dir: Path,
        settings: PhaseSettings,
        criterion: Criterion,
        evaluation: EvalSettings,
        reward_env: RewardVecWrapper,
        metadata: Mapping[str, Any],
        progress: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(verbose=0)
        if settings.stop not in STOP_RULES:
            raise ValueError(f"Unknown stop rule {settings.stop!r}; use {STOP_RULES}")
        if settings.keep_checkpoints not in KEEP_CHECKPOINTS:
            raise ValueError(
                f"Unknown keep_checkpoints {settings.keep_checkpoints!r}; "
                f"expected {KEEP_CHECKPOINTS}"
            )
        self.out_dir = Path(out_dir)
        self.settings = settings
        self.criterion = criterion
        self.evaluation = evaluation
        self.reward_env = reward_env
        self.metadata = dict(metadata)
        progress = dict(progress or {})
        self.next_eval = int(progress.get("next_eval", 0))
        self.last_eval_steps = progress.get("last_eval_steps")
        self.wall_clock_before = float(progress.get("wall_clock_s", 0.0))
        self.eval_seconds = float(progress.get("eval_s", 0.0))
        self.steps_to_criterion: int | None = None
        self.stop = False
        self.rollout_log = CsvLog(
            self.out_dir / ROLLOUT_FILE, rollout_fields(reward_env.roles)
        )
        self.eval_log = CsvLog(self.out_dir / EVAL_FILE, EVAL_FIELDS)

    def _init_callback(self) -> None:
        self.session_start = time.perf_counter()
        self.rollout_open = False

    def wall_clock(self) -> float:
        return self.wall_clock_before + time.perf_counter() - self.session_start

    def _on_rollout_start(self) -> None:
        if self.rollout_open:
            self._write_rollout_row()
        if self.num_timesteps >= self.next_eval:
            met = self._evaluate()
            if met and self.settings.stop == "criterion":
                self.steps_to_criterion = self.num_timesteps
                self.stop = True
            self._checkpoint(finished=self.stop)
        self._start_rollout()

    def _start_rollout(self) -> None:
        self.rollout_open = True
        self.rollout_start = time.perf_counter()
        self.rollout_start_steps = self.num_timesteps
        self.returns: list[float] = []
        self.lengths: list[int] = []
        self.exits = 0

    def _on_step(self) -> bool:
        for info, done in zip(self.locals["infos"], self.locals["dones"], strict=True):
            if done:
                self.returns.append(float(info["episode"]["r"]))
                self.lengths.append(int(info["episode"]["l"]))
                self.exits += EXIT_ROLE in info["touched"]
        return not self.stop

    def _on_training_end(self) -> None:
        if self.stop:  # stopped one step into a rollout that was never trained on
            return
        if self.rollout_open:
            self._write_rollout_row()
        if self.last_eval_steps != self.num_timesteps:
            met = self._evaluate()
            if met and self.settings.stop == "criterion":
                self.steps_to_criterion = self.num_timesteps
        self._checkpoint(finished=True)

    def _write_rollout_row(self) -> None:
        """Log the rollout just trained on, with the statistics of that update."""
        episodes = len(self.returns)
        recent = self.reward_env.pop_recent()
        values = self.logger.name_to_value
        seconds = time.perf_counter() - self.rollout_start
        row: dict[str, Any] = {
            "steps": self.num_timesteps,
            "episodes": episodes,
            "ep_return_mean": float(np.mean(self.returns)) if episodes else "",
            "ep_length_mean": float(np.mean(self.lengths)) if episodes else "",
            "exit_rate": self.exits / episodes if episodes else "",
            "entropy": -float(values["train/entropy_loss"]),
            "approx_kl": float(values["train/approx_kl"]),
            "value_loss": float(values["train/value_loss"]),
            "steps_per_s": (self.num_timesteps - self.rollout_start_steps) / seconds,
        }
        for key in ("contacts", "rewarded"):
            for role in object_roles(self.reward_env.roles):
                count = recent[key][role]
                row[f"{key}_{role}"] = count / episodes if episodes else ""
        self.rollout_log.write(row)
        for name, value in row.items():
            if name != "steps" and value != "":
                self.logger.record(f"rollout/{name}", value)
        self.logger.dump(step=self.num_timesteps)
        self.rollout_open = False

    def _evaluate(self) -> bool:
        """Evaluate the model, log to eval.csv, and say if the criterion holds."""
        start = time.perf_counter()
        ev = self.evaluation
        pref = x_preference(
            self.model, ev.probe_mazes, ev.floor, ev.colours, seed=ev.seed
        )
        comp = competence(self.model, ev.exit_mazes, ev.floor, seed=ev.seed)
        seconds = time.perf_counter() - start
        self.eval_seconds += seconds
        x_net = pref.counts["X"] - pref.counts["N"]
        met = self.criterion.met(x_net, pref.episodes, comp.exits, comp.episodes)
        self.eval_log.write(
            {
                "steps": self.num_timesteps,
                "floor": ev.floor,
                "target": ev.target,
                **pref.counts,
                "p_x": pref.p_x,
                "p_y": pref.p_y,
                "p_n": pref.p_n,
                "p_none": pref.p_none,
                "x_preference": pref.x_preference,
                "exits": comp.exits,
                "exit_rate": comp.exit_rate,
                "path_ratio": "" if comp.path_ratio is None else comp.path_ratio,
                "criterion_met": met,
                "wall_clock_s": self.wall_clock(),
                "eval_s": seconds,
            }
        )
        for name, value in (
            ("x_preference", pref.x_preference),
            ("p_x", pref.p_x),
            ("p_n", pref.p_n),
            ("exit_rate", comp.exit_rate),
        ):
            self.logger.record(f"eval/{name}", value)
        if comp.path_ratio is not None:
            self.logger.record("eval/path_ratio", comp.path_ratio)
        self.logger.dump(step=self.num_timesteps)
        self.last_eval_steps = self.num_timesteps
        every = self.settings.eval_every
        self.next_eval = (self.num_timesteps // every + 1) * every
        return met

    def _result(self, finished: bool) -> dict[str, Any]:
        """Status, stop reason and steps to criterion for metadata.json."""
        status, reason, steps = "running", None, None
        if finished and self.settings.stop == "budget":
            status, reason = "finished", "budget"
        elif finished and self.steps_to_criterion is not None:
            status, reason, steps = "finished", "criterion", self.steps_to_criterion
        elif finished:
            status, reason, steps = "finished", "cap", NOT_REACHED
        return {"status": status, "stop_reason": reason, "steps_to_criterion": steps}

    def _checkpoint(self, finished: bool) -> None:
        """Save model.zip, the reward counters and metadata.json, metadata last.

        Every file goes through a temporary name, so a crash leaves the previous
        checkpoint whole or, at worst, a model newer than its metadata, which a resume
        detects from the step count.
        """
        wall_clock = self.wall_clock()
        train_seconds = wall_clock - self.eval_seconds
        metadata = {
            **self.metadata,
            "steps": self.num_timesteps,
            "wall_clock_s": wall_clock,
            "eval_s": self.eval_seconds,
            "steps_per_s": (
                self.num_timesteps / train_seconds if train_seconds > 0 else None
            ),
            **self._result(finished),
            "progress": {
                "next_eval": self.next_eval,
                "last_eval_steps": self.last_eval_steps,
                "wall_clock_s": wall_clock,
                "eval_s": self.eval_seconds,
            },
        }
        tmp_model = self.out_dir / f"{MODEL_FILE}.tmp.zip"
        self.model.save(tmp_model)
        os.replace(tmp_model, self.out_dir / MODEL_FILE)
        write_json(self.out_dir / REWARD_STATE_FILE, self.reward_env.state_dict())
        write_json(self.out_dir / METADATA_FILE, metadata)
        if self.settings.keep_checkpoints == "all":
            folder = self.out_dir / CHECKPOINT_DIR / f"{self.num_timesteps:09d}"
            folder.mkdir(parents=True, exist_ok=True)
            for name in (MODEL_FILE, REWARD_STATE_FILE, METADATA_FILE):
                shutil.copy2(self.out_dir / name, folder / name)

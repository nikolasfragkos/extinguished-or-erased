"""Measure PPO training speed on RelapseMaze on this machine.

One measurement trains PPO from configs/ppo.yaml on four RelapseMaze environments
(roles X, Y, N and E, floor A, step cost only), warms up for 10k steps and then times
a further ``--steps`` steps. ``--parallel JOBSxTHREADS`` starts that many measurements
together as separate processes. ``--suite`` runs every measurement as a separate
process: (a) one job at a time for each VecEnv class and torch thread count, (b) 1, 2
and 3 jobs together with the fastest single-job setting and (c) 4x1, 6x1 and 3x2 jobs x
threads with DummyVecEnv. Only the suite writes runs/benchmark/results.csv.

Usage:
    .venv/bin/python scripts/benchmark.py --vec dummy --threads 2
    .venv/bin/python scripts/benchmark.py --parallel 3x2
    .venv/bin/python scripts/benchmark.py --suite
"""

import argparse
import csv
import datetime
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

os.environ["SDL_VIDEODRIVER"] = "dummy"

import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor

from relapse.env import colour_assignment, load_env_config, make_env

REPO_ROOT = Path(__file__).resolve().parents[1]
ENV_CONFIG = REPO_ROOT / "configs" / "env.yaml"
PPO_CONFIG = REPO_ROOT / "configs" / "ppo.yaml"
OUT_DIR = REPO_ROOT / "runs" / "benchmark"

ROLES = ("X", "Y", "N", "E")
FLOOR = "A"
WARMUP_STEPS = 10_000
DEFAULT_STEPS = 100_000
VEC_CLASSES = {"dummy": DummyVecEnv, "subproc": SubprocVecEnv}
SUITE_THREADS = (1, 2, 3)
SUITE_JOBS = (1, 2, 3)
# Part (c): (jobs, threads) with DummyVecEnv, for many runs sharing the CPU
SUITE_EXTRA = ((4, 1), (6, 1), (3, 2))
SUITE_EXTRA_VEC = "dummy"
PPO_CONFIG_KEYS = ("policy", "n_envs", "device", "kwargs")
PARALLEL_NOTE = (
    "Parallel totals add the jobs' rates; the jobs start together but do not finish"
    " at exactly the same moment."
)


@dataclass
class Result:
    """One row of results.csv; ``job`` is the job index, or "total" for a sum row."""

    part: str
    vec: str
    threads: int
    n_jobs: int
    job: int | str
    steps: int
    seconds: float
    steps_per_s: float


def load_ppo_config(path: str | Path = PPO_CONFIG) -> dict[str, Any]:
    """Read the PPO configuration and check that every key is present."""
    with Path(path).open() as f:
        ppo_cfg = yaml.safe_load(f)
    missing = [key for key in PPO_CONFIG_KEYS if key not in ppo_cfg]
    if missing:
        raise ValueError(f"{path} is missing keys {missing}")
    return ppo_cfg


def build_model(vec: str, seed: int) -> PPO:
    """PPO from configs/ppo.yaml on n_envs RelapseMaze environments.

    Environment i is seeded with seed + i, as in training.
    """
    env_cfg = load_env_config(ENV_CONFIG)
    ppo_cfg = load_ppo_config(PPO_CONFIG)
    colours = colour_assignment(seed)
    factories = [
        make_env(env_cfg, FLOOR, ROLES, colours, seed + i)
        for i in range(int(ppo_cfg["n_envs"]))
    ]
    vec_env = VecMonitor(VEC_CLASSES[vec](factories))
    return PPO(
        ppo_cfg["policy"],
        vec_env,
        device=ppo_cfg["device"],
        seed=seed,
        verbose=0,
        **ppo_cfg["kwargs"],
    )


def measure(
    vec: str, threads: int, steps: int, seed: int, warmup: int = WARMUP_STEPS
) -> dict[str, Any]:
    """Warm up, then time ``steps`` further training steps.

    PPO trains in whole rollouts of n_steps * n_envs steps, so the steps taken are
    rounded up; the rate uses the steps actually taken.
    """
    torch.set_num_threads(threads)
    model = build_model(vec, seed)
    try:
        model.learn(total_timesteps=warmup)
        start_steps = model.num_timesteps
        start = time.perf_counter()
        model.learn(total_timesteps=steps, reset_num_timesteps=False)
        seconds = time.perf_counter() - start
        taken = model.num_timesteps - start_steps
    finally:
        model.get_env().close()
    return {
        "vec": vec,
        "threads": threads,
        "seed": seed,
        "steps": taken,
        "seconds": seconds,
        "steps_per_s": taken / seconds,
    }


def job_command(
    vec: str, threads: int, steps: int, seed: int, result_file: Path
) -> list[str]:
    """Command that runs one measurement in a fresh process and saves it as JSON."""
    return [
        sys.executable,
        str(Path(__file__).resolve()),
        "--vec",
        vec,
        "--threads",
        str(threads),
        "--steps",
        str(steps),
        "--seed",
        str(seed),
        "--result-file",
        str(result_file),
    ]


def run_jobs(
    vec: str, threads: int, steps: int, seeds: Sequence[int], log_dir: Path
) -> list[dict[str, Any]]:
    """Start one measurement per seed at the same time and wait for all of them."""
    log_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        procs = []
        for job, seed in enumerate(seeds):
            name = f"{vec}_t{threads}_n{len(seeds)}_job{job}"
            result_file = Path(tmp) / f"{name}.json"
            log_path = log_dir / f"{name}.log"
            with log_path.open("w") as log:
                proc = subprocess.Popen(
                    job_command(vec, threads, steps, seed, result_file),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            procs.append((proc, result_file, log_path))
        results = []
        for proc, result_file, log_path in procs:
            if proc.wait() != 0:
                raise RuntimeError(f"Measurement failed; see {log_path}")
            results.append(json.loads(result_file.read_text()))
    return results


def fastest_setting(results: Sequence[Result]) -> tuple[str, int]:
    """The (vec, threads) of the fastest single-job measurement."""
    best = max(results, key=lambda r: r.steps_per_s)
    return best.vec, best.threads


def parse_parallel(text: str) -> tuple[int, int]:
    """Parse JOBSxTHREADS, e.g. "6x1", into (jobs, threads), both positive."""
    parts = text.lower().split("x")
    if len(parts) != 2 or not all(part.isdigit() for part in parts):
        raise ValueError(f"Expected JOBSxTHREADS such as 6x1, not {text!r}")
    jobs, threads = int(parts[0]), int(parts[1])
    if jobs <= 0 or threads <= 0:
        raise ValueError(f"Jobs and threads must be positive: {text!r}")
    return jobs, threads


def parallel_rows(
    vec: str, threads: int, jobs: Sequence[dict[str, Any]], part: str = "parallel"
) -> list[Result]:
    """One row per job plus a total row whose rate is the sum of the jobs' rates."""
    n_jobs = len(jobs)
    rows = [
        Result(
            part,
            vec,
            threads,
            n_jobs,
            job,
            r["steps"],
            r["seconds"],
            r["steps_per_s"],
        )
        for job, r in enumerate(jobs)
    ]
    rows.append(
        Result(
            part,
            vec,
            threads,
            n_jobs,
            "total",
            sum(r.steps for r in rows),
            max(r.seconds for r in rows),
            sum(r.steps_per_s for r in rows),
        )
    )
    return rows


def cpu_model() -> str:
    """The CPU model name from /proc/cpuinfo, or platform.processor() elsewhere."""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def system_info() -> dict[str, str]:
    """Machine and software details for the header of results.csv."""
    return {
        "cpu": cpu_model(),
        "logical_cores": str(os.cpu_count()),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "date": datetime.date.today().isoformat(),
    }


def write_results(path: Path, info: dict[str, str], rows: Sequence[Result]) -> None:
    """Write the header comments, then one CSV row per result."""
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [field.name for field in fields(Result)]
    with path.open("w", newline="") as f:
        for key, value in info.items():
            f.write(f"# {key}: {value}\n")
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            values = asdict(row)
            values["seconds"] = f"{row.seconds:.1f}"
            values["steps_per_s"] = f"{row.steps_per_s:.1f}"
            writer.writerow(values)


def format_table(rows: Sequence[Result]) -> str:
    """A plain-text table of the results."""
    header = ("part", "vec", "threads", "jobs", "job", "steps", "seconds", "steps/s")
    lines = [
        (
            r.part,
            r.vec,
            str(r.threads),
            str(r.n_jobs),
            str(r.job),
            f"{r.steps:,}",
            f"{r.seconds:.1f}",
            f"{r.steps_per_s:.1f}",
        )
        for r in rows
    ]
    widths = [max(len(cell) for cell in col) for col in zip(header, *lines)]
    return "\n".join(
        "  ".join(cell.rjust(width) for cell, width in zip(line, widths))
        for line in (header, *lines)
    )


def run_parallel(
    vec: str,
    n_jobs: int,
    threads: int,
    steps: int,
    seed: int,
    log_dir: Path,
    part: str = "parallel",
) -> list[Result]:
    """Run n_jobs measurements together, job j with seed + j, and add a total row."""
    seeds = [seed + job for job in range(n_jobs)]
    jobs = run_jobs(vec, threads, steps, seeds, log_dir)
    return parallel_rows(vec, threads, jobs, part)


def run_suite(steps: int, seed: int, out_dir: Path) -> list[Result]:
    """(a) single jobs, (b) parallel jobs at the fastest setting, (c) extra setups."""
    log_dir = out_dir / "logs"
    rows: list[Result] = []
    for vec in VEC_CLASSES:
        for threads in SUITE_THREADS:
            (r,) = run_jobs(vec, threads, steps, [seed], log_dir)
            rows.append(
                Result(
                    "single",
                    vec,
                    threads,
                    1,
                    0,
                    r["steps"],
                    r["seconds"],
                    r["steps_per_s"],
                )
            )
            print(
                f"single {vec}, {threads} threads: {r['steps_per_s']:.1f} steps/s",
                flush=True,
            )

    vec, threads = fastest_setting(rows)
    print(f"Fastest single job: {vec}, {threads} threads", flush=True)
    for n_jobs in SUITE_JOBS:
        job_rows = run_parallel(vec, n_jobs, threads, steps, seed, log_dir)
        rows.extend(job_rows)
        print(
            f"parallel {n_jobs}x{threads}: {job_rows[-1].steps_per_s:.1f} steps/s"
            " in total",
            flush=True,
        )

    for n_jobs, threads in SUITE_EXTRA:
        job_rows = run_parallel(
            SUITE_EXTRA_VEC, n_jobs, threads, steps, seed, log_dir, "parallel-c"
        )
        rows.extend(job_rows)
        print(
            f"parallel-c {n_jobs}x{threads}: {job_rows[-1].steps_per_s:.1f} steps/s"
            " in total",
            flush=True,
        )
    return rows


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse and check the command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--vec", choices=list(VEC_CLASSES), default="dummy")
    parser.add_argument("--threads", type=int, default=1, help="torch CPU threads")
    parser.add_argument(
        "--steps", type=int, default=DEFAULT_STEPS, help="timed steps after warm-up"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--parallel",
        metavar="JOBSxTHREADS",
        help="run that many jobs together, e.g. 6x1, with --vec (default dummy)",
    )
    parser.add_argument(
        "--suite", action="store_true", help="run the full benchmark and write the CSV"
    )
    parser.add_argument("--result-file", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.threads <= 0:
        parser.error("--threads must be positive")
    if args.steps <= 0:
        parser.error("--steps must be positive")
    if args.parallel is not None:
        if args.suite:
            parser.error("--parallel and --suite cannot be combined")
        try:
            args.parallel = parse_parallel(args.parallel)
        except ValueError as error:
            parser.error(str(error))
    return args


def main(argv: list[str] | None = None) -> None:
    """Run one measurement, parallel jobs with --parallel, or the suite with --suite."""
    args = parse_args(argv)
    if args.suite:
        rows = run_suite(args.steps, args.seed, OUT_DIR)
        path = OUT_DIR / "results.csv"
        write_results(path, system_info(), rows)
        print(f"\n{format_table(rows)}")
        print(f"\n{PARALLEL_NOTE}")
        print(f"Wrote {path}")
        return

    if args.parallel is not None:
        n_jobs, threads = args.parallel
        rows = run_parallel(
            args.vec, n_jobs, threads, args.steps, args.seed, OUT_DIR / "logs"
        )
        print(f"{format_table(rows)}\n\n{PARALLEL_NOTE}", flush=True)
        return

    result = measure(args.vec, args.threads, args.steps, args.seed)
    if args.result_file is not None:
        args.result_file.write_text(json.dumps(result))
    print(
        f"{result['vec']}, {result['threads']} threads: {result['steps']:,} steps in"
        f" {result['seconds']:.1f} s = {result['steps_per_s']:.1f} steps/s",
        flush=True,
    )


if __name__ == "__main__":
    main()

"""Run, list or check every training run of the study (docs/design.md, "Phases and stopping").

Per seed: the main and X-naive acquisitions, the six removals, DRA's resurgence and the
five reacquisitions, 14 runs, so 140 for the ten seeds. With seed 1 selected, its four
reacquisitions are also re-run under clips.yaml with every checkpoint kept.

Each run is a separate python -m relapse.train process. It starts once the run whose
model it continues has finished. Finished runs are skipped and interrupted ones resumed,
so the same command continues a stopped study. Nothing is ever deleted: a run folder
that holds files but no metadata.json stops the script before anything starts. If a run
fails, no new one starts, the others finish, and the exit status is 1. Each run's output
goes to <runs-dir>/logs/.

Never run two copies on the same folder: a run that is still training elsewhere looks
the same as an interrupted one.

--dry-run prints the commands of all selected runs in order, as in a clean clone.
--check reports for every run whether it is finished and whether it started from the
expected model, by SHA-256. Neither trains anything.

Usage:
    python scripts/run_study.py --dry-run
    python scripts/run_study.py [--jobs N] [--seeds S ...] [--runs-dir DIR]
    python scripts/run_study.py --check
"""

import argparse
import shlex
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

sys.dont_write_bytecode = True  # write nothing outside runs/, not even scripts/__pycache__
sys.path.insert(0, str(Path(__file__).resolve().parent))

import analyse as an

from relapse.callbacks import METADATA_FILE, MODEL_FILE, file_sha256, read_json
from relapse.train import load_experiment_config, phase_dir

EXPERIMENT_DIR = an.MAIN_EXPERIMENT.parent
CLIPS = "clips"
CLIPS_SEED = 1
LOG_DIR = "logs"
DEFAULT_JOBS = 3  # configs/experiments/main.yaml: 3 jobs x 2 threads per job
POLL_SECONDS = 1.0

# What a run's folder holds
NEW = "missing"
UNFINISHED = "unfinished"
FINISHED = "finished"
BLOCKED = f"files but no {METADATA_FILE}"


@dataclass(frozen=True)
class Job:
    """One training run: its folder, and the folder of the run it starts from."""

    experiment: str
    seed: int
    group: str
    phase: str
    folder: Path
    start: Path | None = None

    @property
    def name(self) -> str:
        return f"{self.experiment}-s{self.seed}-{self.group}-{self.phase}"


# The study


def seed_jobs(runs_dir: Path, seed: int) -> list[Job]:
    """A seed's 14 runs, each after the run it starts from."""

    def acquisition(group: str) -> Job:
        folder = an.acquisition_dir(runs_dir, seed, group)
        experiment = folder.relative_to(runs_dir).parts[0]  # pilot or main
        return Job(experiment, seed, group, "acquisition", folder)

    def later(group: str, phase: str, start: Path) -> Job:
        folder = an.main_dir(runs_dir, seed, group, phase)
        return Job(an.MAIN, seed, group, phase, folder, start)

    main, xnaive = acquisition(an.ACQUIRED), acquisition(an.XNAIVE)
    removals = {g: later(g, "removal", main.folder) for g in an.REMOVAL_GROUPS}
    starts = {g: job.folder for g, job in removals.items()} | {an.XNAIVE: xnaive.folder}
    resurgence = later(an.RESURGENCE_ARM, "resurgence", starts[an.RESURGENCE_ARM])
    reacquisitions = [later(g, "reacquisition", starts[g]) for g in an.REACQUISITION_GROUPS]
    return [main, xnaive, *removals.values(), resurgence, *reacquisitions]


def clip_jobs(runs_dir: Path) -> list[Job]:
    """Seed 1's reacquisitions of the arms removed in A, under clips.yaml."""
    jobs = []
    for arm in an.ARMS_IN_A:
        folder = phase_dir(runs_dir, Path(CLIPS), CLIPS_SEED, arm, "reacquisition")
        start = an.main_dir(runs_dir, CLIPS_SEED, arm, "removal")
        jobs.append(Job(CLIPS, CLIPS_SEED, arm, "reacquisition", folder, start))
    return jobs


def study_jobs(runs_dir: Path, seeds: Sequence[int]) -> list[Job]:
    """Every run of the seeds, seed by seed, with the clip runs last."""
    jobs = [job for seed in seeds for job in seed_jobs(runs_dir, seed)]
    return jobs + (clip_jobs(runs_dir) if CLIPS_SEED in seeds else [])


# One job


def job_state(folder: Path) -> str:
    """NEW, UNFINISHED, FINISHED or BLOCKED."""
    metadata = folder / METADATA_FILE
    if metadata.exists():
        finished = read_json(metadata).get("status") == "finished"
        return FINISHED if finished else UNFINISHED
    return BLOCKED if folder.exists() and any(folder.iterdir()) else NEW


def _shown(path: Path) -> str:
    """Relative to the repository, where every job runs, if the path is inside it."""
    inside = path.is_relative_to(an.REPO_ROOT)
    return str(path.relative_to(an.REPO_ROOT) if inside else path)


def job_command(job: Job, runs_dir: Path, resume: bool = False) -> list[str]:
    """The training command. A resumed run takes no --init: it has its own checkpoint."""
    command = [sys.executable, "-m", "relapse.train"]
    command += ["--experiment", _shown(EXPERIMENT_DIR / f"{job.experiment}.yaml")]
    command += ["--seed", str(job.seed), "--group", job.group, "--phase", job.phase]
    if resume:
        command.append("--resume")
    elif job.start is not None:
        command += ["--init", _shown(job.start / MODEL_FILE)]
    return [*command, "--runs-dir", _shown(runs_dir)]


# Commands


def count_text(jobs: Sequence[Job]) -> str:
    clips = sum(job.experiment == CLIPS for job in jobs)
    return f"{len(jobs) - clips} study runs + {clips} clip runs = {len(jobs)} in total"


def dry_run(jobs: Sequence[Job], runs_dir: Path) -> None:
    """Print every command in order, then the counts."""
    for job in jobs:
        print(shlex.join(job_command(job, runs_dir)))
    finished = sum(job_state(job.folder) == FINISHED for job in jobs)
    print(f"\n{count_text(jobs)}")
    print(f"{finished} of them already finished in {runs_dir}; a real run skips these")


def job_problems(job: Job, hashes: dict[Path, str]) -> list[str]:
    """What is wrong with a run: its state, and the model it started from."""
    state = job_state(job.folder)
    problems = [] if state == FINISHED else [state]
    if state not in (FINISHED, UNFINISHED):
        return problems
    init = read_json(job.folder / METADATA_FILE)["init"]
    if job.start is None:
        return problems if init is None else [*problems, "started from a model"]
    model = job.start / MODEL_FILE
    if init is None:
        problems.append("started from no model")
    elif not model.exists():
        problems.append(f"its starting model {_shown(model)} is missing")
    else:
        if model not in hashes:
            hashes[model] = file_sha256(model)
        if init["sha256"] != hashes[model]:
            problems.append(f"started from another model than {_shown(model)}")
    return problems


def check(jobs: Sequence[Job]) -> bool:
    """Print every run's verdict and a summary; True if there is no problem."""
    hashes: dict[Path, str] = {}
    failed = 0
    for job in jobs:
        problems = job_problems(job, hashes)
        failed += bool(problems)
        fine = "finished, " + ("new agent" if job.start is None else "init matches")
        verdict = f"PROBLEM  {'; '.join(problems)}" if problems else f"ok       {fine}"
        print(f"{job.name:<36} {verdict}")
    print(f"\n{count_text(jobs)}")
    print(f"{len(jobs) - failed} ok, {failed} with problems")
    return failed == 0


def run_jobs(jobs: Sequence[Job], runs_dir: Path, workers: int) -> bool:
    """Train what is not finished, at most ``workers`` runs at a time; True if all end well."""
    blocked = [job for job in jobs if job_state(job.folder) == BLOCKED]
    if blocked:
        folders = "\n".join(f"  {job.folder}" for job in blocked)
        raise SystemExit(
            f"Nothing started: these folders hold {BLOCKED}, so they can be neither "
            f"resumed nor started. Move them away and run again.\n{folders}"
        )
    waiting = [job for job in jobs if job_state(job.folder) != FINISHED]
    print(f"{count_text(jobs)}; {len(jobs) - len(waiting)} already finished", flush=True)
    log_dir = runs_dir / LOG_DIR
    log_dir.mkdir(parents=True, exist_ok=True)
    running: dict[subprocess.Popen, Job] = {}
    failed: list[Job] = []
    try:
        while running or (waiting and not failed):
            for job in list(waiting):
                if failed or len(running) >= workers:
                    break
                if job.start is None or job_state(job.start) == FINISHED:
                    waiting.remove(job)
                    running[_start(job, runs_dir, log_dir)] = job
            time.sleep(POLL_SECONDS)
            for process in [p for p in running if p.poll() is not None]:
                job = running.pop(process)
                if process.returncode == 0 and job_state(job.folder) == FINISHED:
                    print(f"finished {job.name}", flush=True)
                else:
                    failed.append(job)
                    log = log_dir / f"{job.name}.log"
                    print(f"FAILED   {job.name}, exit {process.returncode}: {log}", flush=True)
    except KeyboardInterrupt:  # Ctrl-C reaches the training processes too
        for process in running:
            process.wait()
        raise SystemExit("Interrupted; run the same command again to continue") from None
    if failed:
        print(f"{len(failed)} failed, {len(waiting)} not started")
    return not failed


def _start(job: Job, runs_dir: Path, log_dir: Path) -> subprocess.Popen:
    """Start a job, or resume it from its checkpoint, with its output added to its log."""
    resume = job_state(job.folder) == UNFINISHED
    command = job_command(job, runs_dir, resume)
    print(f"{'resuming' if resume else 'starting'} {job.name}", flush=True)
    with (log_dir / f"{job.name}.log").open("a") as log:
        log.write(f"{shlex.join(command)}\n")
        log.flush()
        return subprocess.Popen(
            command, cwd=an.REPO_ROOT, stdout=log, stderr=subprocess.STDOUT
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    seeds = load_experiment_config(an.MAIN_EXPERIMENT)["seeds"]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--jobs", type=int, default=DEFAULT_JOBS, metavar="N", help="default: %(default)s"
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        choices=seeds,
        default=seeds,
        metavar="S",
        help="default: every seed of main.yaml",
    )
    parser.add_argument("--runs-dir", type=Path, default=an.RUNS_DIR)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="print the commands only")
    mode.add_argument("--check", action="store_true", help="check the existing runs only")
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")
    return args


def main(argv: list[str] | None = None) -> int:
    """Run one command and return the exit status."""
    args = parse_args(argv)
    runs_dir = args.runs_dir.resolve()
    jobs = study_jobs(runs_dir, sorted(set(args.seeds)))
    if args.dry_run:
        dry_run(jobs, runs_dir)
        return 0
    if args.check:
        return 0 if check(jobs) else 1
    return 0 if run_jobs(jobs, runs_dir, args.jobs) else 1


if __name__ == "__main__":
    sys.exit(main())
